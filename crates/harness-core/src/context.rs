//! Cache-aware context budgeting, assembly, and compaction planning.
//!
//! Three evidence-backed rules shape this module:
//! 1. Prompt caches match an exact token *prefix*, so reusable material must come first and stay
//!    byte-stable (see [`ContextPlan::cacheable_prefix_tokens`]).
//! 2. Long-context models degrade with length even when the answer fits, and distractors hurt more
//!    than neutral text, so assembly ranks and deduplicates instead of stuffing.
//! 3. Compaction is a ladder from least to most lossy: clear consumed tool results, mask old
//!    observations, summarize, and only then drop (see [`plan_compaction`]).

use serde::{Deserialize, Serialize};

use crate::model_profile::ModelProfile;

/// Cheap token estimate used when no model tokenizer is available.
///
/// Counts four ASCII characters per token and one token per non-ASCII character (conservative for
/// CJK). This is a budgeting heuristic, not a billing measurement.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let mut ascii = 0usize;
    let mut wide = 0usize;
    for ch in text.chars() {
        if ch.is_ascii() {
            ascii += 1;
        } else {
            wide += 1;
        }
    }
    (ascii.div_ceil(4) + wide).max(1)
}

/// Role a section plays in the assembled prompt.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum SectionKind {
    Instructions,
    ToolSchema,
    Examples,
    Memory,
    Retrieved,
    History,
    ToolResult,
    UserRequest,
    Scratchpad,
}

impl SectionKind {
    /// Canonical order for the stable zone of the prompt.
    pub fn rank(self) -> u8 {
        match self {
            Self::Instructions => 0,
            Self::ToolSchema => 1,
            Self::Examples => 2,
            Self::Memory => 3,
            Self::Retrieved => 4,
            Self::History => 5,
            Self::ToolResult => 6,
            Self::UserRequest => 7,
            Self::Scratchpad => 8,
        }
    }

    /// Stable sections form the reusable prefix and are placed before dynamic content.
    pub fn is_stable(self) -> bool {
        matches!(
            self,
            Self::Instructions | Self::ToolSchema | Self::Examples | Self::Memory
        )
    }

    /// Higher priority survives eviction longer.
    pub fn default_priority(self) -> u8 {
        match self {
            Self::Instructions | Self::UserRequest => 100,
            Self::ToolSchema => 90,
            Self::Memory => 80,
            Self::Examples => 70,
            Self::Retrieved => 60,
            Self::History => 50,
            Self::ToolResult => 40,
            Self::Scratchpad => 30,
        }
    }

    /// Kinds a compactor is allowed to touch.
    fn is_compactable(self) -> bool {
        matches!(self, Self::Retrieved | Self::History | Self::ToolResult)
    }
}

/// One assembled unit of context. `content` is exactly what the provider will see for this unit.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ContextSection {
    pub id: String,
    pub kind: SectionKind,
    pub content: String,
    /// 0..=100; higher survives eviction longer.
    pub priority: u8,
    /// Pinned sections are never evicted or truncated.
    pub pinned: bool,
    /// Whether this section is byte-stable across turns and therefore cache-prefix friendly.
    pub cacheable: bool,
}

impl ContextSection {
    pub fn new(id: impl Into<String>, kind: SectionKind, content: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind,
            content: content.into(),
            priority: kind.default_priority(),
            pinned: matches!(kind, SectionKind::Instructions | SectionKind::UserRequest),
            cacheable: kind.is_stable(),
        }
    }

    pub fn with_priority(mut self, priority: u8) -> Self {
        self.priority = priority;
        self
    }

    pub fn pinned(mut self) -> Self {
        self.pinned = true;
        self
    }

    pub fn uncached(mut self) -> Self {
        self.cacheable = false;
        self
    }

    pub fn tokens(&self) -> usize {
        estimate_tokens(&self.content)
    }
}

/// Hard budget for one request.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ContextBudget {
    pub window: usize,
    /// Tokens the completion (including always-on reasoning) will consume.
    pub reserve_output: usize,
    /// Slack for provider chat-template overhead and tokenizer-estimate error.
    pub safety_margin: usize,
}

impl ContextBudget {
    pub fn new(window: usize) -> Self {
        Self {
            window,
            reserve_output: 0,
            safety_margin: 0,
        }
    }

    /// Budget for a model profile. Output is only subtracted when the model shares one window
    /// between input and output (SubQ Savant does).
    pub fn for_profile(profile: &ModelProfile, requested_output: usize) -> Self {
        Self {
            window: profile.context_window,
            reserve_output: if profile.shared_input_output {
                requested_output
            } else {
                0
            },
            safety_margin: 0,
        }
    }

    pub fn with_safety_margin(mut self, margin: usize) -> Self {
        self.safety_margin = margin;
        self
    }

    pub fn input_limit(&self) -> usize {
        self.window
            .saturating_sub(self.reserve_output)
            .saturating_sub(self.safety_margin)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EvictionReason {
    OverBudget,
    Duplicate,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EvictedSection {
    pub id: String,
    pub kind: SectionKind,
    pub tokens: usize,
    pub reason: EvictionReason,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TruncatedSection {
    pub id: String,
    pub original_tokens: usize,
    pub kept_tokens: usize,
}

/// Result of fitting sections into a budget.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ContextPlan {
    pub sections: Vec<ContextSection>,
    pub evicted: Vec<EvictedSection>,
    pub truncated: Vec<TruncatedSection>,
    pub total_tokens: usize,
    pub limit: usize,
    /// Length of the leading run of cacheable sections; this is the reusable prefix.
    pub cacheable_prefix_tokens: usize,
}

impl ContextPlan {
    /// Assemble sections in cache-friendly order, deduplicate, and fit them to `budget`.
    ///
    /// Stable sections come first (canonical order), dynamic sections keep insertion order so
    /// conversation chronology is preserved. When the plan is over budget, the lowest-priority
    /// unpinned sections are dropped first; the marginal section is truncated rather than dropped.
    pub fn assemble(
        sections: impl IntoIterator<Item = ContextSection>,
        budget: ContextBudget,
    ) -> Self {
        let mut indexed: Vec<(usize, ContextSection)> = sections.into_iter().enumerate().collect();
        indexed.sort_by_key(|(index, section)| {
            if section.kind.is_stable() {
                (0u8, section.kind.rank(), *index)
            } else {
                (1u8, 0u8, *index)
            }
        });

        // Deduplicate exact content, keeping the first occurrence in canonical order.
        let mut kept: Vec<ContextSection> = Vec::new();
        let mut seen: Vec<(u64, usize)> = Vec::new();
        let mut evicted: Vec<EvictedSection> = Vec::new();
        for (_, section) in indexed {
            let hash = content_hash(&section.content);
            let duplicate = seen
                .iter()
                .any(|(h, index)| *h == hash && kept[*index].content == section.content);
            if duplicate {
                let tokens = section.tokens();
                evicted.push(EvictedSection {
                    id: section.id,
                    kind: section.kind,
                    tokens,
                    reason: EvictionReason::Duplicate,
                });
            } else {
                seen.push((hash, kept.len()));
                kept.push(section);
            }
        }

        let limit = budget.input_limit();
        let mut total: usize = kept.iter().map(ContextSection::tokens).sum();

        // Evict by (priority, size, order), always protecting pinned sections.
        let mut candidates: Vec<usize> = kept
            .iter()
            .enumerate()
            .filter(|(_, section)| !section.pinned)
            .map(|(index, _)| index)
            .collect();
        candidates.sort_by_key(|&index| {
            (
                kept[index].priority,
                std::cmp::Reverse(kept[index].tokens()),
                index,
            )
        });

        let mut removed = vec![false; kept.len()];
        let mut truncated: Vec<TruncatedSection> = Vec::new();
        for index in candidates {
            if total <= limit {
                break;
            }
            let tokens = kept[index].tokens();
            let excess = total - limit;
            if tokens <= excess {
                evicted.push(EvictedSection {
                    id: kept[index].id.clone(),
                    kind: kept[index].kind,
                    tokens,
                    reason: EvictionReason::OverBudget,
                });
                removed[index] = true;
                total -= tokens;
            } else {
                let target = tokens - excess;
                if target < MIN_TRUNCATED_TOKENS {
                    evicted.push(EvictedSection {
                        id: kept[index].id.clone(),
                        kind: kept[index].kind,
                        tokens,
                        reason: EvictionReason::OverBudget,
                    });
                    removed[index] = true;
                    total -= tokens;
                } else {
                    let content = truncate_middle(&kept[index].content, target);
                    let kept_tokens = estimate_tokens(&content);
                    truncated.push(TruncatedSection {
                        id: kept[index].id.clone(),
                        original_tokens: tokens,
                        kept_tokens,
                    });
                    kept[index].content = content;
                    total = total - tokens + kept_tokens;
                }
            }
        }

        let sections: Vec<ContextSection> = kept
            .into_iter()
            .enumerate()
            .filter(|(index, _)| !removed[*index])
            .map(|(_, section)| section)
            .collect();
        let total_tokens = sections.iter().map(ContextSection::tokens).sum();

        // A cache hit requires an unbroken leading run of cacheable sections.
        let mut cacheable_prefix_tokens = 0usize;
        for section in &sections {
            if !section.cacheable {
                break;
            }
            cacheable_prefix_tokens += section.tokens();
        }

        Self {
            sections,
            evicted,
            truncated,
            total_tokens,
            limit,
            cacheable_prefix_tokens,
        }
    }

    pub fn over_budget(&self) -> usize {
        self.total_tokens.saturating_sub(self.limit)
    }

    /// Render the final prompt. No headers are added: section content is sent verbatim.
    pub fn render(&self) -> String {
        let mut out = String::new();
        for section in &self.sections {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(&section.content);
        }
        out
    }

    pub fn section_ids(&self) -> Vec<&str> {
        self.sections.iter().map(|s| s.id.as_str()).collect()
    }
}

/// Below this remainder it is cleaner to evict a section than to keep a fragment.
pub const MIN_TRUNCATED_TOKENS: usize = 16;

/// Keep the head and tail of an over-long section, eliding the middle.
pub fn truncate_middle(text: &str, target_tokens: usize) -> String {
    if target_tokens == 0 {
        return String::new();
    }
    if estimate_tokens(text) <= target_tokens {
        return text.to_string();
    }
    const MARKER: &str = "\n…[truncated]…\n";
    let marker_tokens = estimate_tokens(MARKER);
    // Count quarter-tokens just as estimate_tokens does. Counting Unicode
    // scalars as ASCII here could make a clipped result larger than its input.
    let fit = |chars: &mut dyn Iterator<Item = char>, tokens: usize| {
        let mut left = tokens.saturating_mul(4);
        let mut bytes = 0;
        for ch in chars {
            let units = if ch.is_ascii() { 1 } else { 4 };
            if left < units {
                break;
            }
            left -= units;
            bytes += ch.len_utf8();
        }
        bytes
    };
    if target_tokens <= marker_tokens + 4 {
        return text[..fit(&mut text.chars(), target_tokens)].to_string();
    }
    let room = target_tokens - marker_tokens;
    let head = fit(&mut text.chars(), room - room / 3);
    let tail = fit(&mut text.chars().rev(), room / 3);
    format!("{}{MARKER}{}", &text[..head], &text[text.len() - tail..])
}

/// Recent tool results are kept verbatim; older ones are cleared to a digest.
pub const DEFAULT_KEEP_RECENT_TOOL_RESULTS: usize = 4;
/// Recent history turns are kept verbatim; older ones are masked.
pub const DEFAULT_KEEP_RECENT_HISTORY: usize = 8;
/// Tokens a masked observation is reduced to.
pub const MASK_DIGEST_TOKENS: usize = 32;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum CompactionAction {
    /// Replace consumed tool output with a one-line digest.
    ClearToolResults {
        section_ids: Vec<String>,
        reclaims: usize,
    },
    /// Replace old observations with a short digest while keeping the action and reasoning.
    MaskObservations {
        section_ids: Vec<String>,
        keep_recent: usize,
        reclaims: usize,
    },
    /// Lossiest reversible step: summarize into an external, retrievable record.
    Summarize {
        section_ids: Vec<String>,
        summary_budget: usize,
        reclaims: usize,
    },
    /// Irreversible last resort.
    Drop {
        section_ids: Vec<String>,
        reclaims: usize,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CompactionPlan {
    pub actions: Vec<CompactionAction>,
    pub before_tokens: usize,
    pub projected_tokens: usize,
    pub target_tokens: usize,
    pub feasible: bool,
}

impl CompactionPlan {
    pub fn is_noop(&self) -> bool {
        self.actions.is_empty()
    }
}

/// Plan compaction for `sections` down to `target_tokens`.
///
/// The ladder is deliberate: cheap and lossless-ish first, irreversible last. Stable sections and
/// pinned sections are never touched.
pub fn plan_compaction(sections: &[ContextSection], target_tokens: usize) -> CompactionPlan {
    let before: usize = sections.iter().map(ContextSection::tokens).sum();
    let mut projected = before;
    // Projected cost per section after the actions chosen so far. Action `reclaims` values are
    // sequential: each is the additional reduction given the earlier actions.
    let mut final_tokens: Vec<usize> = sections.iter().map(ContextSection::tokens).collect();
    let mut actions: Vec<CompactionAction> = Vec::new();
    let mut handled = vec![false; sections.len()];

    // 1. Clear old tool results (the safest, highest-yield step).
    let tool_results: Vec<usize> = (0..sections.len())
        .filter(|&i| {
            compactable(sections, &handled, i) && sections[i].kind == SectionKind::ToolResult
        })
        .collect();
    if tool_results.len() > DEFAULT_KEEP_RECENT_TOOL_RESULTS {
        let old = &tool_results[..tool_results.len() - DEFAULT_KEEP_RECENT_TOOL_RESULTS];
        let reclaims: usize = old
            .iter()
            .map(|&i| final_tokens[i].saturating_sub(MASK_DIGEST_TOKENS))
            .sum();
        if reclaims > 0 {
            for &i in old {
                projected = projected - final_tokens[i] + MASK_DIGEST_TOKENS;
                final_tokens[i] = MASK_DIGEST_TOKENS;
                handled[i] = true;
            }
            actions.push(CompactionAction::ClearToolResults {
                section_ids: old.iter().map(|&i| sections[i].id.clone()).collect(),
                reclaims,
            });
        }
    }
    if projected <= target_tokens {
        return CompactionPlan {
            actions,
            before_tokens: before,
            projected_tokens: projected,
            target_tokens,
            feasible: true,
        };
    }

    // 2. Mask old observations, keeping recent history intact.
    let history: Vec<usize> = (0..sections.len())
        .filter(|&i| compactable(sections, &handled, i) && sections[i].kind == SectionKind::History)
        .collect();
    if history.len() > DEFAULT_KEEP_RECENT_HISTORY {
        let old = &history[..history.len() - DEFAULT_KEEP_RECENT_HISTORY];
        let reclaims: usize = old
            .iter()
            .map(|&i| final_tokens[i].saturating_sub(MASK_DIGEST_TOKENS))
            .sum();
        if reclaims > 0 {
            for &i in old {
                projected = projected - final_tokens[i] + MASK_DIGEST_TOKENS;
                final_tokens[i] = MASK_DIGEST_TOKENS;
                handled[i] = true;
            }
            actions.push(CompactionAction::MaskObservations {
                section_ids: old.iter().map(|&i| sections[i].id.clone()).collect(),
                keep_recent: DEFAULT_KEEP_RECENT_HISTORY,
                reclaims,
            });
        }
    }
    if projected <= target_tokens {
        return CompactionPlan {
            actions,
            before_tokens: before,
            projected_tokens: projected,
            target_tokens,
            feasible: true,
        };
    }

    // 3. Summarize the oldest remaining compactable material into an external record.
    let mut summarize_ids = Vec::new();
    let mut summary_budget = 0usize;
    let mut summarize_reclaims = 0usize;
    let remaining: Vec<usize> = (0..sections.len())
        .filter(|&i| compactable(sections, &handled, i))
        .collect();
    for i in remaining {
        if projected <= target_tokens {
            break;
        }
        let current = final_tokens[i];
        let budget = (current / 4).clamp(64, 800).min(current);
        let reclaim = current - budget;
        if reclaim == 0 {
            continue;
        }
        summarize_ids.push(sections[i].id.clone());
        summary_budget += budget;
        summarize_reclaims += reclaim;
        final_tokens[i] = budget;
        projected -= reclaim;
        handled[i] = true;
    }
    if !summarize_ids.is_empty() {
        actions.push(CompactionAction::Summarize {
            section_ids: summarize_ids,
            summary_budget,
            reclaims: summarize_reclaims,
        });
    }
    if projected <= target_tokens {
        return CompactionPlan {
            actions,
            before_tokens: before,
            projected_tokens: projected,
            target_tokens,
            feasible: true,
        };
    }

    // 4. Drop whatever compactable material is left. Irreversible.
    let mut drop_ids = Vec::new();
    let mut drop_reclaims = 0usize;
    for i in 0..sections.len() {
        if projected <= target_tokens {
            break;
        }
        if sections[i].pinned || !sections[i].kind.is_compactable() || final_tokens[i] == 0 {
            continue;
        }
        drop_reclaims += final_tokens[i];
        projected -= final_tokens[i];
        final_tokens[i] = 0;
        drop_ids.push(sections[i].id.clone());
    }
    if !drop_ids.is_empty() {
        actions.push(CompactionAction::Drop {
            section_ids: drop_ids,
            reclaims: drop_reclaims,
        });
    }

    CompactionPlan {
        actions,
        before_tokens: before,
        projected_tokens: projected,
        target_tokens,
        feasible: projected <= target_tokens,
    }
}

fn compactable(sections: &[ContextSection], handled: &[bool], index: usize) -> bool {
    !handled[index] && !sections[index].pinned && sections[index].kind.is_compactable()
}

fn content_hash(content: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    content.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_profile::subq_savant_1_4;

    fn text(tokens: usize) -> String {
        "x".repeat(tokens * 4)
    }

    fn section(id: &str, kind: SectionKind, tokens: usize) -> ContextSection {
        // Include the id so sections of equal size are not exact duplicates.
        let body = tokens.saturating_mul(4).saturating_sub(id.len());
        ContextSection::new(id, kind, format!("{id}{}", "x".repeat(body)))
    }

    #[test]
    fn truncation_bounds_both_multibyte_and_ascii_tokens() {
        for text in [
            "測試".repeat(80),
            "é123abc東京".repeat(40),
            "ascii".repeat(120),
        ] {
            for target in 0..=estimate_tokens(&text) {
                let clipped = truncate_middle(&text, target);
                assert!(estimate_tokens(&clipped) <= target, "{target}: {clipped}");
                if target >= 16 {
                    assert!(text.starts_with(clipped.chars().next().unwrap()));
                    assert!(text.ends_with(clipped.chars().last().unwrap()));
                }
            }
        }
    }

    #[test]
    fn estimates_tokens() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 2);
        assert_eq!(estimate_tokens(&text(10)), 10);
    }

    #[test]
    fn stable_sections_come_first_and_dynamic_order_is_preserved() {
        let plan = ContextPlan::assemble(
            vec![
                section("h1", SectionKind::History, 10),
                section("i", SectionKind::Instructions, 10),
                section("h2", SectionKind::History, 10),
                section("t", SectionKind::ToolSchema, 10),
            ],
            ContextBudget::new(10_000),
        );
        assert_eq!(plan.section_ids(), vec!["i", "t", "h1", "h2"]);
        // Instructions + tool schema are the cacheable leading run.
        assert_eq!(plan.cacheable_prefix_tokens, 20);
    }

    #[test]
    fn deduplicates_exact_content() {
        let plan = ContextPlan::assemble(
            vec![
                ContextSection::new("a", SectionKind::Retrieved, text(10)),
                ContextSection::new("b", SectionKind::Retrieved, text(10)),
                section("c", SectionKind::History, 5),
            ],
            ContextBudget::new(10_000),
        );
        assert_eq!(plan.section_ids(), vec!["a", "c"]);
        assert_eq!(plan.evicted.len(), 1);
        assert_eq!(plan.evicted[0].reason, EvictionReason::Duplicate);
    }

    #[test]
    fn evicts_lowest_priority_unpinned_first() {
        let plan = ContextPlan::assemble(
            vec![
                section("i", SectionKind::Instructions, 60),
                section("h", SectionKind::History, 60),
                section("m", SectionKind::Memory, 40),
            ],
            ContextBudget::new(100),
        );
        // Instructions (pinned, 60) + memory (80 priority, 40) = 100; history is evicted.
        assert_eq!(plan.section_ids(), vec!["i", "m"]);
        assert_eq!(plan.evicted[0].id, "h");
        assert_eq!(plan.evicted[0].reason, EvictionReason::OverBudget);
        assert_eq!(plan.total_tokens, 100);
    }

    #[test]
    fn truncates_the_marginal_section_instead_of_dropping_it() {
        let plan = ContextPlan::assemble(
            vec![
                section("i", SectionKind::Instructions, 60),
                section("h", SectionKind::History, 60),
            ],
            ContextBudget::new(80),
        );
        assert_eq!(plan.section_ids(), vec!["i", "h"]);
        assert_eq!(plan.truncated.len(), 1);
        assert!(plan.truncated[0].kept_tokens >= 15);
        assert!(
            plan.over_budget() <= 4,
            "estimate should land near the limit"
        );
        let kept = &plan.sections[1].content;
        assert!(kept.contains("[truncated]"), "keeps head and tail");
    }

    #[test]
    fn pinned_sections_can_exceed_the_budget() {
        let plan = ContextPlan::assemble(
            vec![
                section("i", SectionKind::Instructions, 120),
                section("u", SectionKind::UserRequest, 20),
            ],
            ContextBudget::new(100),
        );
        assert_eq!(plan.total_tokens, 140);
        assert_eq!(plan.over_budget(), 40);
        assert!(plan.evicted.is_empty());
    }

    #[test]
    fn shared_window_reserves_output() {
        let profile = subq_savant_1_4();
        let budget = ContextBudget::for_profile(&profile, 250_000);
        assert_eq!(budget.input_limit(), 3_750_000);
        let generic = crate::model_profile::generic_autoregressive();
        assert_eq!(
            ContextBudget::for_profile(&generic, 250_000).input_limit(),
            128_000
        );
    }

    #[test]
    fn compactor_is_a_noop_under_target() {
        let sections = vec![section("h", SectionKind::History, 100)];
        let plan = plan_compaction(&sections, 1_000);
        assert!(plan.is_noop());
        assert!(plan.feasible);
    }

    #[test]
    fn compactor_clears_old_tool_results_first() {
        let mut sections = vec![section("i", SectionKind::Instructions, 100)];
        for i in 0..6 {
            sections.push(section(&format!("tr{i}"), SectionKind::ToolResult, 100));
        }
        let plan = plan_compaction(&sections, 500);
        assert!(matches!(
            plan.actions.first(),
            Some(CompactionAction::ClearToolResults { section_ids, .. }) if section_ids.len() == 2
        ));
        assert!(plan.projected_tokens <= 500);
    }

    #[test]
    fn compactor_never_touches_pinned_or_stable_material() {
        let sections = vec![
            section("i", SectionKind::Instructions, 1_000),
            section("t", SectionKind::ToolSchema, 1_000),
            section("h", SectionKind::History, 500),
        ];
        let plan = plan_compaction(&sections, 10);
        for action in &plan.actions {
            match action {
                CompactionAction::ClearToolResults { section_ids, .. }
                | CompactionAction::MaskObservations { section_ids, .. }
                | CompactionAction::Summarize { section_ids, .. }
                | CompactionAction::Drop { section_ids, .. } => {
                    assert!(!section_ids.contains(&"i".to_string()));
                    assert!(!section_ids.contains(&"t".to_string()));
                }
            }
        }
    }

    #[test]
    fn compactor_escalates_to_summarize_then_drop() {
        let mut sections = vec![section("i", SectionKind::Instructions, 50)];
        for i in 0..20 {
            sections.push(section(&format!("h{i}"), SectionKind::History, 100));
        }
        let plan = plan_compaction(&sections, 100);
        let kinds: Vec<&str> = plan
            .actions
            .iter()
            .map(|action| match action {
                CompactionAction::ClearToolResults { .. } => "clear",
                CompactionAction::MaskObservations { .. } => "mask",
                CompactionAction::Summarize { .. } => "summarize",
                CompactionAction::Drop { .. } => "drop",
            })
            .collect();
        assert_eq!(kinds, vec!["mask", "summarize", "drop"]);
        assert!(plan.feasible);
    }

    #[test]
    fn compactor_reports_infeasible_when_only_pinned_remains() {
        let sections = vec![section("i", SectionKind::Instructions, 500)];
        let plan = plan_compaction(&sections, 10);
        assert!(!plan.feasible);
        assert!(plan.actions.is_empty());
    }
}
