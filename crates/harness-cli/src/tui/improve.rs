//! Preview and execution share one suite, budget and parameter selection.
//! Constructing a preview makes no writes and contacts no model.

use std::path::{Path, PathBuf};

use harness_core::HarnessConfig;
use ratatui::{
    style::Style,
    text::{Line, Span},
};

use crate::agent_cli::AgentArgs;
use crate::evolve::{BUNDLED_SUITE, CHALLENGE_SUITE, HARD_SUITE, presets, same_harness};
use crate::plural;

pub const RUNS: usize = 2;
pub const CANDIDATES: usize = 2;

/// The command token is already in the editor. Complete only its argument.
pub fn choices(prefix: &str, running: bool) -> Vec<super::app::Item> {
    let mut items = vec![
        ("plan", "Preview workload without model calls"),
        ("plan challenge", "Preview the eight-task transfer suite"),
        ("plan hard", "Preview the 13-task repository suite"),
        (
            "compare",
            "Measure the presets and your harness without switching",
        ),
        ("compare challenge", "Compare on all eight transfer tasks"),
        ("compare hard", "Compare on all 13 repository tasks"),
        ("challenge", "Start one transfer round with this model"),
        ("hard", "Start one repository search round"),
        ("status", "Compare search, confirmation and held-out scores"),
        ("insights", "Inspect strategies and recent experiments"),
        ("show", "Enter a candidate id to inspect its checks"),
        ("history", "Review past decisions"),
        ("rollback", "Restore the previous harness for this model"),
        ("init", "Create .arh/suite.jsonl in this project"),
        ("stop", "Cancel the active search"),
    ];
    if prefix.starts_with("plan ") {
        items.extend([
            ("plan compare", "Preview a comparison without starting it"),
            ("plan compare challenge", "Preview a transfer comparison"),
            ("plan compare hard", "Preview a repository comparison"),
            (
                "plan compare hard guided",
                "Preview guided on repository tasks",
            ),
            ("plan compare hard flow", "Preview flow on repository tasks"),
            (
                "plan compare guided",
                "Preview a paired comparison with guided",
            ),
            ("plan compare flow", "Preview a paired comparison with flow"),
            (
                "plan compare challenge guided",
                "Preview guided on transfer tasks",
            ),
            (
                "plan compare challenge flow",
                "Preview flow on transfer tasks",
            ),
        ]);
    }
    if prefix.starts_with("compare ") {
        items.extend([
            ("compare guided", "Compare guided with your active harness"),
            ("compare flow", "Compare flow with your active harness"),
            ("compare hard guided", "Test guided on repository tasks"),
            ("compare hard flow", "Test flow on repository tasks"),
            (
                "compare challenge guided",
                "Test guided against your harness on transfer tasks",
            ),
            (
                "compare challenge flow",
                "Test flow against your harness on transfer tasks",
            ),
        ]);
    }
    if running {
        items.sort_by_key(|(arg, _)| match *arg {
            "status" => 0,
            "stop" => 1,
            _ => 2,
        });
    } else {
        items.insert(0, ("", "Start two rounds with this model"));
    }
    items
        .into_iter()
        // Enter after a space keeps the complete command, e.g. "compare ".
        .filter(|(arg, _)| {
            arg.starts_with(prefix)
                || (*arg == prefix.trim_end()
                    && matches!(
                        *arg,
                        "plan"
                            | "compare"
                            | "compare challenge"
                            | "plan compare"
                            | "plan compare challenge"
                            | "compare hard"
                            | "plan compare hard"
                    ))
        })
        .map(|(arg, detail)| super::app::Item {
            label: format!("/improve {arg}").trim_end().to_string(),
            detail: detail.into(),
            value: if arg.is_empty() {
                String::new()
            } else {
                format!("{arg} ")
            },
            ..Default::default()
        })
        .collect()
}

/// The child reopens stored credentials by endpoint. Passing the preset's
/// default env var explicitly would override a key saved through /key.
pub fn auth_flags(spec: &harness_core::EndpointSpec) -> Vec<String> {
    if spec.api_key.is_some() || spec.protocol == harness_core::Protocol::ChatGpt {
        Vec::new()
    } else if let Some(env) = &spec.api_key_env {
        vec!["--api-key-env".into(), env.clone()]
    } else {
        vec!["--keyless".into()]
    }
}

fn turns(agent: &AgentArgs) -> usize {
    agent.max_turns.unwrap_or(30).clamp(1, 30)
}

/// The search runs in a separate process. Preserve the session's explicit
/// limits and denials even though task workspaces are disposable.
pub fn task_flags(agent: &AgentArgs) -> Vec<String> {
    let mut args = vec![
        "--max-turns".into(),
        turns(agent).to_string(),
        "--sandbox".into(),
        agent.sandbox.clone(),
        "--no-network".into(),
    ];
    if agent.read_only {
        args.push("--read-only".into());
    }
    if agent.no_tools {
        args.push("--no-tools".into());
    }
    if let Some(timeout) = agent.timeout {
        args.extend(["--timeout".into(), timeout.to_string()]);
    }
    if let Some(cost) = agent.max_cost {
        args.extend(["--max-cost".into(), cost.to_string()]);
    }
    if let Some(tokens) = agent.max_tokens {
        args.extend(["--max-tokens".into(), tokens.to_string()]);
    }
    for rule in &agent.rules {
        args.push(format!("--allow={rule}"));
    }
    args
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SuiteKind {
    Default,
    Challenge,
    Hard,
}

impl SuiteKind {
    fn suffix(self) -> &'static str {
        match self {
            Self::Default => "",
            Self::Challenge => " challenge",
            Self::Hard => " hard",
        }
    }
}

pub struct Search {
    pub preview: bool,
    pub compare: bool,
    pub against: Option<HarnessConfig>,
    pub suite: SuiteKind,
    pub rounds: usize,
}

impl Search {
    pub fn parse(input: &str) -> Result<Self, &'static str> {
        let mut words = input.split_whitespace().peekable();
        let preview = words.next_if_eq(&"plan").is_some();
        let compare = words.next_if_eq(&"compare").is_some();
        let suite = if words.next_if_eq(&"challenge").is_some() {
            SuiteKind::Challenge
        } else if words.next_if_eq(&"hard").is_some() {
            SuiteKind::Hard
        } else {
            SuiteKind::Default
        };
        if compare {
            const USAGE: &str =
                "/improve [plan] compare [challenge|hard] [preset] · choose one built-in harness";
            let against = words
                .next()
                .map(|name| HarnessConfig::preset(name).ok_or(USAGE))
                .transpose()?;
            if words.next().is_some() {
                return Err(USAGE);
            }
            return Ok(Self {
                preview,
                compare,
                against,
                suite,
                rounds: 0,
            });
        }
        let rounds = match words.next() {
            Some(value) => value.parse::<usize>().unwrap_or(0),
            None if suite != SuiteKind::Default => 1,
            None => 2,
        };
        if words.next().is_some() || !(1..=20).contains(&rounds) {
            return Err(
                "/improve [plan] [challenge|hard] [1-20] · status · insights · show <id> · history · rollback · init · stop",
            );
        }
        Ok(Self {
            preview,
            compare,
            against: None,
            suite,
            rounds,
        })
    }
}

pub struct Suite {
    pub path: PathBuf,
    pub label: String,
    pub bundled: Option<&'static str>,
    search: usize,
    held: usize,
}

impl Suite {
    pub fn select(root: &Path, store: &Path, kind: SuiteKind) -> Result<Self, String> {
        let project = root.join(".arh/suite.jsonl");
        let (path, label, bundled) = match kind {
            SuiteKind::Challenge => (
                store.join("transfer-suite.jsonl"),
                "the 8-task transfer challenge".into(),
                Some(CHALLENGE_SUITE),
            ),
            SuiteKind::Hard => (
                store.join("hard-suite.jsonl"),
                "the 13-task repository suite".into(),
                Some(HARD_SUITE),
            ),
            SuiteKind::Default if project.try_exists().map_err(|e| e.to_string())? => {
                (project.clone(), project.display().to_string(), None)
            }
            SuiteKind::Default => (
                store.join("bundled-suite.jsonl"),
                "the bundled coding suite".into(),
                Some(BUNDLED_SUITE),
            ),
        };
        let tasks = match bundled {
            Some(text) => harness_core::evolve::parse_suite(&path, text)?,
            None => harness_core::load_suite(&path)?,
        };
        let search = tasks.iter().filter(|t| t.split == "search").count();
        if search == 0 {
            return Err("The suite needs at least one search task".into());
        }
        Ok(Self {
            path,
            label,
            bundled,
            search,
            held: tasks.len() - search,
        })
    }

    pub fn has_test(&self) -> bool {
        self.held != 0
    }

    pub fn preview(&self, request: &Search, current: &HarnessConfig, agent: &AgentArgs) -> String {
        let turns = turns(agent);
        let base = match &request.against {
            Some(harness) => vec![harness.clone()],
            None => presets(agent),
        };
        let seeds = base.len() + usize::from(!base.iter().any(|c| same_harness(c, current)));
        let harnesses = plural(seeds, "harness");
        let turn_limit = plural(turns, "turn");
        let mut price = agent.max_cost.map_or(String::new(), |dollars| {
            format!(" The ${dollars:.2} spend limit applies per priced run.")
        });
        if agent.no_tools {
            price.push_str(" Task agents have no tools.");
        } else if agent.read_only {
            price.push_str(" Read-only agents cannot complete tasks that require file changes.");
        }
        if !agent.supports_flow() {
            price.push_str(" The `flow` preset needs a shell, so it is omitted.");
        }
        let suite = request.suite.suffix();
        if request.compare {
            let (target, argument) = match &request.against {
                Some(h) => (format!("`{}`", h.name), format!(" {}", h.name)),
                None => ("the available presets".into(), String::new()),
            };
            let count = self.search + self.held;
            let attempts = seeds * count * RUNS;
            return format!(
                "**Comparison preview** · {}\n\n\
                 Test {target} and your active harness (`{}`), counting each configuration once.\n\n\
                 {harnesses} × {} × {RUNS} fresh attempts = **{attempts} task runs**. \
                 Up to {turn_limit} per run.{price}\n\n\
                 {} · {} held out · No proposals or automatic switch.\n\n\
                 `/improve compare{suite}{argument}` starts this comparison. `/improve stop` cancels it.",
                self.label,
                current.name,
                plural(count, "task"),
                plural(self.search, "search task"),
                self.held
            );
        }
        let proposed = request.rounds * CANDIDATES;
        let search = (seeds + proposed) * self.search * RUNS;
        let confirmation = 2 * self.search * RUNS;
        let test = 2 * self.held * RUNS;
        let cap = search + confirmation + test;
        let mut plan = format!(
            "**Search preview** · {}\n\n\
            {} · {} held out · {RUNS} attempts each\n\n\
            - Start with {harnesses}, including `{}`\n\
            - Ask for up to {proposed} changes in {}\n\
            - Allow up to {search} search runs, {confirmation} fresh confirmation runs and {test} held-out runs\n\n\
            A fresh study can use **up to {cap} task runs** plus {}, with up to {turn_limit} each. \
            Resume reuses complete search scores and retries unfinished candidates.",
            self.label,
            plural(self.search, "search task"),
            self.held,
            current.name,
            plural(request.rounds, "round"),
            plural(request.rounds, "proposer run")
        );
        plan.push_str(&price);
        if !self.has_test() {
            plan.push_str("\n\nScores only. Add held-out tasks to enable automatic adoption.");
        } else {
            plan.push_str("\n\nA challenger must win twice and preserve every held-out task's solve count. Use `/improve rollback` to undo adoption.");
        }
        plan.push_str(&format!(
            "\n\n`/improve{suite} {}` starts this search. `/improve stop` cancels it.",
            request.rounds
        ));
        plan
    }
}

/// Keep the evaluator's receipts even when the check ends in a long stack
/// trace. Limit output to the diagnostic tail instead of pasting a test script.
pub fn check_excerpt(body: &str) -> String {
    use crate::agent_cli::clip;
    let mut lines = body.lines().peekable();
    let mut excerpt = Vec::new();
    if let Some(raw) = lines
        .peek()
        .and_then(|s| s.strip_prefix("changed files = "))
        && let Ok(files) = serde_json::from_str::<Vec<String>>(raw)
    {
        lines.next();
        excerpt.push(if files.is_empty() {
            "No declared file changed".to_string()
        } else {
            format!("Changed · {}", clip(&files.join(", "), 180))
        });
    }
    if let Some(detail) = lines
        .peek()
        .and_then(|s| s.strip_prefix("tool activity = "))
    {
        excerpt.push(clip(detail, 240));
    }
    let tail = body.find("\nexit: ").map_or(body, |i| &body[i + 1..]);
    let mut output: Vec<_> = tail
        .trim_end()
        .lines()
        .rev()
        .take(8)
        .map(|line| clip(line, 300))
        .collect();
    output.reverse();
    excerpt.extend(output);
    excerpt.join("\n")
}

/// A snapshot of the visible numbers only. Reflow it when a split pane is
/// resized, without touching the filesystem or loading the study again.
#[derive(Debug, Clone)]
pub struct Board(Vec<Row>);

#[derive(Debug, Clone)]
struct Row {
    id: String,
    name: String,
    current: bool,
    phases: [Option<(usize, usize)>; 3],
    tokens: String,
}

impl Board {
    pub fn new(infos: &[crate::evolve::CandidateInfo], current: &HarnessConfig) -> Self {
        let mut scored: Vec<_> = infos
            .iter()
            .filter_map(|info| Some((info, info.search.as_ref()?)))
            .collect();
        scored.sort_by(|(_, a), (_, b)| harness_core::improvement::rank(b, a));
        let rows = scored
            .into_iter()
            .map(|(info, search)| {
                let phases = [Some(search), info.confirm.as_ref(), info.test.as_ref()]
                    .map(|score| score.map(|s| (s.solves(), s.attempts())));
                Row {
                    id: info.id.clone(),
                    name: info
                        .config
                        .name
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" "),
                    current: same_harness(&info.config, current),
                    phases,
                    tokens: search
                        .tokens_per_success()
                        .map_or("—".to_string(), |t| harness_tui::glyphs::tokens(t as u64)),
                }
            })
            .collect();
        Self(rows)
    }

    pub fn render(&self, width: usize, t: &super::theme::Theme) -> Vec<Line<'static>> {
        use super::transcript::clip_width;
        use unicode_width::UnicodeWidthStr;

        let muted = Style::default().fg(t.dim);
        if self.0.is_empty() {
            return vec![Line::styled(
                clip_width("  Waiting for the first score", width),
                muted,
            )];
        }
        let labels = ["Search", "Confirm", "Held out"];
        let cell = |value: Option<(usize, usize)>| match value {
            None => ("—".into(), muted),
            Some((n, total)) => {
                let color = if n == 0 {
                    t.warn
                } else if n == total {
                    t.ok
                } else {
                    t.text
                };
                (format!("{n}/{total}"), Style::default().fg(color))
            }
        };
        let sizes: [usize; 4] = std::array::from_fn(|i| {
            if i < labels.len() && self.0.iter().all(|r| r.phases[i].is_none()) {
                return 0;
            }
            let heading = labels.get(i).copied().unwrap_or("Tok/solve");
            let longest = self
                .0
                .iter()
                .map(|r| {
                    if i == 3 {
                        r.tokens.width()
                    } else {
                        cell(r.phases[i]).0.width()
                    }
                })
                .max()
                .unwrap_or(0);
            2 + longest.max(heading.len())
        });
        let name_width = width.saturating_sub(sizes.iter().sum()).min(50);
        let mut lines = Vec::new();
        if name_width >= 20 {
            let mut header = vec![Span::styled(
                format!("{:<name_width$}", "  Harness · ◆ active"),
                muted,
            )];
            for (label, size) in labels
                .into_iter()
                .chain(["Tok/solve"])
                .zip(sizes)
                .filter(|(_, size)| *size > 0)
            {
                header.push(Span::styled(format!("{label:>size$}"), muted));
            }
            lines.push(Line::from(header));
        }
        for row in &self.0 {
            let identity = format!(
                "{}{}  {}{}",
                if row.current { "◆ " } else { "  " },
                row.id,
                if row.current && name_width < 20 {
                    "active · "
                } else {
                    ""
                },
                row.name
            );
            let style = if row.current {
                Style::default()
                    .fg(t.accent)
                    .add_modifier(ratatui::style::Modifier::BOLD)
            } else {
                Style::default().fg(t.text)
            };
            if name_width < 20 {
                lines.push(Line::styled(clip_width(&identity, width), style));
                let mut detail = Vec::new();
                for ((label, phase), size) in labels.into_iter().zip(row.phases).zip(sizes) {
                    if size == 0 {
                        continue;
                    }
                    let (value, color) = cell(phase);
                    detail.push(Span::styled(format!("{label} "), muted));
                    detail.push(Span::styled(format!("{value}  "), color));
                }
                detail.push(Span::styled(format!("{} tok/solve", row.tokens), muted));
                let indent = vec![Span::raw(" ".repeat(2.min(width.saturating_sub(1))))];
                lines.extend(super::markdown::wrap(
                    detail,
                    width.max(1),
                    indent.clone(),
                    indent,
                ));
            } else {
                let name = clip_width(&identity, name_width);
                let pad = name_width.saturating_sub(name.width());
                let mut fields = vec![Span::styled(name, style), Span::raw(" ".repeat(pad))];
                for (phase, size) in row
                    .phases
                    .into_iter()
                    .zip(sizes)
                    .filter(|(_, size)| *size > 0)
                {
                    let (value, color) = cell(phase);
                    fields.push(Span::styled(format!("{value:>size$}"), color));
                }
                fields.push(Span::styled(
                    format!("{:>size$}", row.tokens, size = sizes[3]),
                    muted,
                ));
                lines.push(Line::from(fields));
            }
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_saved_key_has_precedence_and_never_appears_in_search_arguments() {
        let mut spec =
            harness_core::EndpointSpec::resolve("local", Some("fixture"), None, None, true)
                .unwrap();
        assert_eq!(auth_flags(&spec), ["--keyless"]);
        spec.api_key_env = Some("FIXTURE_KEY".into());
        assert_eq!(auth_flags(&spec), ["--api-key-env", "FIXTURE_KEY"]);
        spec.api_key = Some("fixture-only".into());
        assert!(auth_flags(&spec).is_empty());
    }

    #[test]
    fn diagnostic_tail_preserves_edit_evidence_without_dumping_the_grader() {
        let log = format!(
            "changed files = []\ntool activity = 3 calls\n$ long check\nexit: Some(1)\n{}failure",
            "trace\n".repeat(50)
        );
        let text = check_excerpt(&log);
        assert!(text.contains("No declared file changed") && text.contains("3 calls"));
        assert!(text.ends_with("failure") && !text.contains("long check"));
        assert_eq!(text.lines().count(), 10);
        assert_eq!(check_excerpt("$ false\nexit: Some(1)\n"), "exit: Some(1)");
    }

    #[test]
    fn score_board_reflows_without_dropping_any_phase() {
        let board = Board(vec![
            Row {
                id: "c004".into(),
                name: "静かな夜 · verify once before finishing".into(),
                current: true,
                phases: [Some((4, 4)), Some((2, 4)), Some((2, 2))],
                tokens: "18.9k".into(),
            },
            Row {
                id: "c000".into(),
                name: "flow".into(),
                current: false,
                phases: [Some((0, 4)), None, None],
                tokens: "—".into(),
            },
        ]);
        let mut no_confirmation = board.clone();
        no_confirmation.0[0].phases[1] = None;
        for width in [42, 120] {
            let lines = no_confirmation.render(width, &Default::default());
            let text = lines
                .iter()
                .map(Line::to_string)
                .collect::<Vec<_>>()
                .join("\n");
            assert!(text.contains("Held out") && !text.contains("Confirm"));
        }
        for width in 16..=200 {
            let lines = board.render(width, &Default::default());
            assert!(
                lines.iter().all(|line| line.width() <= width),
                "overflow at {width}"
            );
            let text = lines
                .iter()
                .map(Line::to_string)
                .collect::<Vec<_>>()
                .join("\n");
            for label in [
                "c004", "c000", "4/4", "2/4", "2/2", "0/4", "18.9k", "active",
            ] {
                assert!(
                    text.contains(label),
                    "{label} missing at width {width}: {text}"
                );
            }
            if width > 66 {
                assert_eq!(lines.len(), 3);
                assert_eq!(lines[0].width(), lines[1].width());
                assert_eq!(lines[0].width(), lines[2].width());
            }
        }
    }

    #[test]
    fn comparisons_preserve_restrictions_and_skip_unavailable_shell_preset() {
        let agent = AgentArgs {
            sandbox: "off".into(),
            read_only: true,
            rules: vec!["!read_file:private".into()],
            timeout: Some(9),
            max_turns: Some(7),
            max_tokens: Some(999),
            ..Default::default()
        };
        let flags = task_flags(&agent);
        for item in [
            "--read-only",
            "--allow=!read_file:private",
            "--no-network",
            "off",
            "7",
            "9",
            "999",
        ] {
            assert!(flags.iter().any(|f| f == item), "{item}");
        }
        let path = std::env::temp_dir().join(harness_core::new_id("compare-preview"));
        let request = Search::parse("plan compare challenge").unwrap();
        let suite = Suite::select(&path, &path, SuiteKind::Challenge).unwrap();
        let preview = suite.preview(&request, &HarnessConfig::guided(), &agent);
        assert!(preview.contains("16 task runs") && preview.contains("Read-only"));
        assert!(preview.contains("1 harness × 8 tasks"));
    }

    #[test]
    fn hard_suite_has_a_dry_preview_and_explicit_split_sizes() {
        let path = std::env::temp_dir().join(harness_core::new_id("hard-preview"));
        let request = Search::parse("plan compare hard guided").unwrap();
        assert!(request.preview && request.compare && request.suite == SuiteKind::Hard);
        let suite = Suite::select(&path, &path, request.suite).unwrap();
        assert_eq!((suite.search, suite.held), (7, 6));
        assert!(suite.path.ends_with("hard-suite.jsonl"));
        let preview = suite.preview(&request, &HarnessConfig::flow(), &AgentArgs::default());
        assert!(preview.contains("2 harnesses × 13 tasks × 2 fresh attempts = **52 task runs**"));
        assert!(preview.contains("7 search tasks · 6 held out"));
        assert!(preview.contains("\n\n`/improve compare hard guided`"));
        let plan = Search::parse("plan hard").unwrap();
        assert_eq!(plan.rounds, 1);
        let text = suite.preview(&plan, &HarnessConfig::flow(), &AgentArgs::default());
        assert!(text.contains("7 search tasks") && text.contains("6 held out"));
        assert!(text.contains("up to 108 task runs") && text.contains("`/improve hard 1`"));
        assert_eq!(
            choices("plan compare hard gu", false)[0].value,
            "plan compare hard guided "
        );
        assert_eq!(choices("compare hard ", false)[0].value, "compare hard ");
        assert!(Search::parse("compare hard 2").is_err());
        assert!(Search::parse("hard challenge").is_err());
        assert!(!path.exists());
    }

    #[test]
    fn one_named_preset_is_compared_only_to_the_current_configuration() {
        let path = std::env::temp_dir().join(harness_core::new_id("compare-pair"));
        let suite = Suite::select(&path, &path, SuiteKind::Challenge).unwrap();
        let request = Search::parse("plan compare challenge guided").unwrap();
        let agent = AgentArgs::default();
        let mut custom = HarnessConfig::guided();
        let single = suite.preview(&request, &custom, &agent);
        assert!(single.contains("1 harness × 8 tasks") && single.contains("16 task runs"));
        custom.plan_first = true;
        let pair = suite.preview(&request, &custom, &agent);
        assert!(pair.contains("2 harnesses × 8 tasks") && pair.contains("32 task runs"));
        assert!(pair.contains("`/improve compare challenge guided`"));
        assert!(!path.exists());
        assert!(Search::parse("compare /tmp/file").is_err());
        assert!(Search::parse("compare flow guided").is_err());
        let options = choices("compare challenge gu", false);
        assert_eq!(options[0].value, "compare challenge guided ");
    }

    #[test]
    fn previews_are_read_only_and_include_both_validation_stages() {
        let path = std::env::temp_dir().join(harness_core::new_id("no-preview-writes"));
        let request = Search::parse("plan challenge").unwrap();
        assert!(request.preview && request.suite == SuiteKind::Challenge);
        let suite = Suite::select(&path, &path, SuiteKind::Challenge).unwrap();
        let preview = suite.preview(
            &request,
            &HarnessConfig::flow(),
            &AgentArgs {
                max_cost: Some(0.1),
                ..Default::default()
            },
        );
        assert!(preview.contains("up to 64 task runs") && preview.contains("per priced run"));
        assert!(preview.contains("2 harnesses") && preview.contains("in 1 round\n"));
        assert!(preview.contains("plus 1 proposer run,"));
        assert!(preview.contains("/improve challenge 1"));
        let request = Search::parse("plan").unwrap();
        let suite = Suite::select(&path, &path, SuiteKind::Default).unwrap();
        assert!(
            suite
                .preview(&request, &HarnessConfig::guided(), &AgentArgs::default())
                .contains("up to 72 task runs")
        );
        let compare = Search::parse("plan compare challenge").unwrap();
        assert!(compare.compare && compare.suite == SuiteKind::Challenge && compare.preview);
        let transfer = Suite::select(&path, &path, SuiteKind::Challenge).unwrap();
        let trial = transfer.preview(&compare, &HarnessConfig::guided(), &AgentArgs::default());
        assert!(trial.contains("32 task runs") && trial.contains("No proposals"));
        assert!(Search::parse("compare 1").is_err());
        assert!(!path.exists());
        for bad in ["plan 0", "plan challenge 21", "plan 2 trailing", "bad"] {
            assert!(Search::parse(bad).is_err());
        }
    }
}
