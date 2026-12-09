//! Project memory: every saved session is an archive the agent can search or read.
//!
//! Two ways in, over the same files, because they suit different models and questions:
//!
//! - **Recall** (memo-style retrieval): BM25+ over session chunks with date-anchored windows,
//!   a recency intent, supersession (a newer near-duplicate outranks the older one), and
//!   query-focused packing into a token budget. Zero model calls; milliseconds.
//! - **Read** (RLM-style, Zhang/Kraska/Khattab 2025; Prime Intellect's RLMEnv): each session is
//!   also rendered as plain text next to its log, so a model can grep, slice, and fan
//!   `arh -p --no-tools --map` sub-calls over the archive instead of loading it into context.
//!
//! Nothing here deletes or rewrites history. Compaction can therefore drop text from the
//! context while the raw turn stays retrievable by id.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{Datelike, Local, NaiveDate, TimeZone};
use serde_json::{Value, json};

use crate::context::{estimate_tokens, truncate_middle};
use crate::session::{Event, EventKind, SessionLog};
use crate::tools::{Permission, ToolCall, ToolExecutor, ToolSpec};

/// Longest chunk indexed as one unit, in characters; longer text is split into windows.
const CHUNK_CHARS: usize = 1_600;
const CHUNK_OVERLAP: usize = 200;
/// Newest sessions are indexed first, up to this many bytes of logs.
const MAX_SCAN_BYTES: u64 = 64 * 1024 * 1024;
const DAY: u64 = 86_400;

/// One searchable piece of a session.
#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    /// `<session>#<seq>`, plus `.<part>` for windows of long text.
    pub id: String,
    pub session: String,
    pub seq: u64,
    pub at: u64,
    /// `user`, `assistant`, or `tool <name>`.
    pub label: String,
    pub call_id: Option<String>,
    pub text: String,
}

/// The turns of a session as chunks, unsplit (one per message or tool result).
pub fn session_turns(session: &str, events: &[Event]) -> Vec<Chunk> {
    let mut calls: HashMap<&str, (&str, &Value)> = HashMap::new();
    for event in events {
        if let EventKind::ToolCall {
            call_id,
            tool,
            arguments,
        } = &event.kind
        {
            calls.insert(call_id, (tool, arguments));
        }
    }
    let mut out = Vec::new();
    for event in events {
        let (label, call_id, text) = match &event.kind {
            EventKind::UserMessage { text } => ("user".to_string(), None, text.clone()),
            EventKind::ModelReply { text, .. } if !text.trim().is_empty() => {
                ("assistant".to_string(), None, text.clone())
            }
            EventKind::ToolResult {
                call_id,
                tool,
                ok,
                output,
                ..
            } => {
                let invocation = calls
                    .get(call_id.as_str())
                    .map(|(_, args)| describe_arguments(args))
                    .unwrap_or_default();
                let status = if *ok { "" } else { " (failed)" };
                let text = if invocation.is_empty() {
                    output.clone()
                } else {
                    format!("$ {invocation}{status}\n{output}")
                };
                (format!("tool {tool}"), Some(call_id.clone()), text)
            }
            EventKind::Verification { passed, output } => (
                "verification".to_string(),
                None,
                format!("passed: {passed}\n{output}"),
            ),
            _ => continue,
        };
        out.push(Chunk {
            id: format!("{session}#{}", event.seq),
            session: session.to_string(),
            seq: event.seq,
            at: event.at,
            label,
            call_id,
            text,
        });
    }
    out
}

/// A one-line rendering of tool arguments: the command, path, or compact JSON.
fn describe_arguments(arguments: &Value) -> String {
    for key in ["command", "cmd", "path", "pattern", "query", "goal"] {
        if let Some(text) = arguments.get(key).and_then(Value::as_str) {
            return clip(text, 400);
        }
    }
    clip(&arguments.to_string(), 300)
}

fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let cut: String = text.chars().take(max).collect();
    format!("{cut}…")
}

/// Split long turns into overlapping windows so each indexed unit is about one screen.
fn split_chunk(chunk: Chunk) -> Vec<Chunk> {
    let chars: Vec<char> = chunk.text.chars().collect();
    if chars.len() <= CHUNK_CHARS {
        return vec![chunk];
    }
    let mut parts = Vec::new();
    let mut start = 0;
    let mut part = 1;
    while start < chars.len() {
        let end = (start + CHUNK_CHARS).min(chars.len());
        parts.push(Chunk {
            id: format!("{}.{part}", chunk.id),
            text: chars[start..end].iter().collect(),
            ..chunk.clone()
        });
        if end == chars.len() {
            break;
        }
        start = end - CHUNK_OVERLAP;
        part += 1;
    }
    parts
}

/// Parse a JSONL session leniently: a torn last line (crash mid-write) must not hide the rest.
pub fn read_events(path: &Path) -> Vec<Event> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// The session name used in chunk ids: the log's file stem.
pub fn session_name(path: &Path) -> String {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Save a session log and its plain-text rendering (`<stem>.md`) side by side.
pub fn save_session(log: &SessionLog, path: &Path) -> Result<(), String> {
    log.save(path)?;
    let text = render_session(&session_name(path), &log.events);
    // The rendering is a convenience for grep; failing to write it must not fail the save.
    let _ = fs::write(path.with_extension("md"), text);
    Ok(())
}

/// A session as plain text with a header per turn, for grep/sed and `--map` sub-calls.
pub fn render_session(session: &str, events: &[Event]) -> String {
    let model = events.iter().find_map(|event| match &event.kind {
        EventKind::SessionStarted { model, .. } => Some(model.clone()),
        _ => None,
    });
    let started = events.first().map(|event| event.at).unwrap_or(0);
    let mut out = format!("# Session {session} · {}", format_time(started));
    if let Some(model) = model {
        out.push_str(&format!(" · {model}"));
    }
    out.push('\n');
    for turn in session_turns(session, events) {
        let call = turn
            .call_id
            .as_deref()
            .map(|id| format!(" ({id})"))
            .unwrap_or_default();
        out.push_str(&format!(
            "\n## #{} · {} · {}{call}\n{}\n",
            turn.seq,
            format_time(turn.at),
            turn.label,
            turn.text.trim_end()
        ));
    }
    out
}

/// `2026-12-10 14:03` in local time.
pub fn format_time(at: u64) -> String {
    Local
        .timestamp_opt(at as i64, 0)
        .single()
        .map(|time| time.format("%Y-%m-%d %H:%M").to_string())
        .unwrap_or_else(|| at.to_string())
}

// ── tokenizer ────────────────────────────────────────────────────────

const STOPWORDS: &[&str] = &[
    "a", "about", "after", "all", "also", "am", "an", "and", "any", "are", "as", "at", "be",
    "been", "before", "but", "by", "can", "could", "did", "do", "does", "for", "from", "get",
    "got", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me",
    "my", "no", "not", "of", "on", "or", "our", "so", "some", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "us", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
];

/// Words that express "most recent" intent rather than content.
const RECENCY_WORDS: &[&str] = &[
    "latest",
    "current",
    "currently",
    "now",
    "recent",
    "recently",
    "newest",
    "last",
];

fn stem(word: &str) -> String {
    if word.len() > 4 && word.ends_with("ies") {
        return format!("{}y", &word[..word.len() - 3]);
    }
    if word.len() > 3 && word.ends_with('s') && !word.ends_with("ss") && !word.ends_with("us") {
        return word[..word.len() - 1].to_string();
    }
    word.to_string()
}

/// Lowercased terms; `snake_case` and `dotted.names` also contribute their parts.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
        if raw.is_empty() {
            continue;
        }
        let lower = raw.to_lowercase();
        let mut push = |word: &str| {
            if word.chars().count() >= 2 && !STOPWORDS.contains(&word) {
                out.push(stem(word));
            }
        };
        push(&lower);
        if lower.contains('_') {
            for part in lower.split('_') {
                push(part);
            }
        }
        // camelCase parts.
        let mut part = String::new();
        let mut parts = Vec::new();
        for c in raw.chars() {
            if c.is_uppercase() && !part.is_empty() {
                parts.push(std::mem::take(&mut part));
            }
            part.extend(c.to_lowercase());
        }
        parts.push(part);
        if parts.len() > 1 {
            for part in parts {
                push(&part);
            }
        }
    }
    out
}

// ── queries ──────────────────────────────────────────────────────────

/// A parsed recall query.
#[derive(Clone, Debug, PartialEq)]
pub struct Query {
    pub terms: Vec<String>,
    /// Inclusive start, exclusive end (unix seconds).
    pub window: Option<(u64, u64)>,
    pub recency: bool,
}

/// Pull date anchors ("yesterday", "last week", "3 days ago", "2026-12-03", "in march") and a
/// recency intent ("latest", "current") out of the query; the rest are search terms.
pub fn parse_query(text: &str, now: u64) -> Query {
    let lower = text.to_lowercase();
    let today = Local
        .timestamp_opt(now as i64, 0)
        .single()
        .map(|time| time.date_naive())
        .unwrap_or_default();
    let midnight = |date: NaiveDate| -> u64 {
        date.and_hms_opt(0, 0, 0)
            .and_then(|time| Local.from_local_datetime(&time).earliest())
            .map(|time| time.timestamp().max(0) as u64)
            .unwrap_or(0)
    };
    let start_today = midnight(today);
    let mut window = None;
    let mut consumed: Vec<String> = Vec::new();
    let words: Vec<&str> = lower
        .split(|c: char| !(c.is_alphanumeric() || c == '-'))
        .filter(|w| !w.is_empty())
        .collect();
    for (i, word) in words.iter().enumerate() {
        let next = words.get(i + 1).copied().unwrap_or("");
        let found = match *word {
            "today" => Some((start_today, now + 1)),
            "yesterday" => Some((start_today.saturating_sub(DAY), start_today)),
            "week" if i > 0 && matches!(words[i - 1], "this" | "past") => {
                Some((now.saturating_sub(7 * DAY), now + 1))
            }
            "week" if i > 0 && words[i - 1] == "last" => {
                Some((now.saturating_sub(14 * DAY), now.saturating_sub(5 * DAY)))
            }
            "month" if i > 0 && matches!(words[i - 1], "this" | "past") => {
                Some((now.saturating_sub(31 * DAY), now + 1))
            }
            "month" if i > 0 && words[i - 1] == "last" => {
                Some((now.saturating_sub(62 * DAY), now.saturating_sub(25 * DAY)))
            }
            number if next == "days" && words.get(i + 2) == Some(&"ago") => {
                number.parse::<u64>().ok().map(|n| {
                    let day = start_today.saturating_sub(n * DAY);
                    (day.saturating_sub(DAY), day + 2 * DAY)
                })
            }
            date if date.len() == 10 => NaiveDate::parse_from_str(date, "%Y-%m-%d")
                .ok()
                .map(|date| (midnight(date), midnight(date) + DAY)),
            name => month_number(name).map(|month| {
                let year = if month > today.month() {
                    today.year() - 1
                } else {
                    today.year()
                };
                let first = NaiveDate::from_ymd_opt(year, month, 1).unwrap_or(today);
                let next_first = if month == 12 {
                    NaiveDate::from_ymd_opt(year + 1, 1, 1)
                } else {
                    NaiveDate::from_ymd_opt(year, month + 1, 1)
                }
                .unwrap_or(today);
                (midnight(first), midnight(next_first))
            }),
        };
        if let Some(found) = found {
            window = Some(found);
            consumed.push(word.to_string());
            for helper in [
                "this", "past", "last", "days", "ago", "week", "month", "in", "on",
            ] {
                consumed.push(helper.into());
            }
            if word.parse::<u64>().is_ok() {
                consumed.push(word.to_string());
            }
        }
    }
    let recency = window.is_none()
        && RECENCY_WORDS
            .iter()
            .any(|word| words.iter().any(|w| w == word));
    let consumed: HashSet<String> = consumed.into_iter().collect();
    let mut cleaned = text.to_string();
    for word in &consumed {
        if word.len() == 10 && NaiveDate::parse_from_str(word, "%Y-%m-%d").is_ok() {
            cleaned = cleaned.replace(word.as_str(), " ");
        }
    }
    let terms = tokenize(&cleaned)
        .into_iter()
        .filter(|term| !consumed.contains(term))
        .filter(|term| !RECENCY_WORDS.contains(&term.as_str()))
        .filter(|term| !matches!(term.as_str(), "today" | "yesterday"))
        .collect();
    Query {
        terms,
        window,
        recency,
    }
}

fn month_number(word: &str) -> Option<u32> {
    const MONTHS: [&str; 12] = [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ];
    // "may" is too common as a verb to anchor a date on its own.
    MONTHS
        .iter()
        .position(|month| *month == word && word != "may")
        .map(|index| index as u32 + 1)
}

// ── index ────────────────────────────────────────────────────────────

/// A ranked chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub chunk: usize,
    pub score: f64,
    /// A newer chunk that says nearly the same thing.
    pub superseded_by: Option<usize>,
}

/// BM25+ over session chunks.
#[derive(Default)]
pub struct MemoryIndex {
    pub chunks: Vec<Chunk>,
    postings: HashMap<String, Vec<(usize, u32)>>,
    lengths: Vec<u32>,
    sets: Vec<HashSet<String>>,
    total_length: u64,
}

impl MemoryIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Index every session log (`*.jsonl`) in `dir`, newest first, up to a byte budget.
    pub fn load(dir: &Path) -> Self {
        let mut index = Self::new();
        for path in session_files(dir) {
            index.add_events(&session_name(&path), &read_events(&path));
        }
        index
    }

    pub fn add_events(&mut self, session: &str, events: &[Event]) {
        for turn in session_turns(session, events) {
            for chunk in split_chunk(turn) {
                self.add(chunk);
            }
        }
    }

    fn add(&mut self, chunk: Chunk) {
        let index = self.chunks.len();
        let tokens = tokenize(&chunk.text);
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        for token in &tokens {
            *counts.entry(token.clone()).or_default() += 1;
        }
        for (term, count) in &counts {
            self.postings
                .entry(term.clone())
                .or_default()
                .push((index, *count));
        }
        self.lengths.push(tokens.len() as u32);
        self.total_length += tokens.len() as u64;
        self.sets.push(counts.into_keys().collect());
        self.chunks.push(chunk);
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Rank chunks for `query`. Chunks with no query term never match.
    pub fn search(&self, query: &Query, now: u64, limit: usize) -> Vec<Hit> {
        if self.chunks.is_empty() || limit == 0 {
            return Vec::new();
        }
        let n = self.chunks.len() as f64;
        let average = (self.total_length as f64 / n).max(1.0);
        let (k1, b, delta) = (1.2, 0.75, 1.0);
        let mut scores: HashMap<usize, f64> = HashMap::new();
        let unique: HashSet<&String> = query.terms.iter().collect();
        for term in unique {
            let Some(postings) = self.postings.get(term) else {
                continue;
            };
            let df = postings.len() as f64;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            for &(chunk, tf) in postings {
                let tf = tf as f64;
                let length = self.lengths[chunk] as f64;
                let norm = tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * length / average));
                *scores.entry(chunk).or_default() += idf * (norm + delta);
            }
        }
        // A date-only query ("what did we do yesterday") still has an answer.
        if query.terms.is_empty()
            && let Some((start, end)) = query.window
        {
            for (index, chunk) in self.chunks.iter().enumerate() {
                if chunk.at >= start && chunk.at < end {
                    scores.insert(index, 1.0);
                }
            }
        }
        let mut hits: Vec<Hit> = scores
            .into_iter()
            .map(|(chunk, score)| {
                let at = self.chunks[chunk].at;
                let age_days = now.saturating_sub(at) as f64 / DAY as f64;
                let mut score = score;
                if let Some((start, end)) = query.window {
                    score *= if at >= start && at < end { 2.0 } else { 0.35 };
                }
                let recency = if query.recency { 0.6 } else { 0.1 };
                score *= 1.0 + recency * (-age_days / 7.0).exp();
                Hit {
                    chunk,
                    score,
                    superseded_by: None,
                }
            })
            .collect();
        sort_hits(&mut hits, &self.chunks);
        hits.truncate(limit * 4);
        self.supersede(&mut hits);
        hits.truncate(limit);
        hits
    }

    /// A newer chunk that overlaps an older one heavily supersedes it: the older is demoted (and
    /// dropped when nearly identical), so the current state of a fact is read first.
    fn supersede(&self, hits: &mut Vec<Hit>) {
        let mut drop = HashSet::new();
        for i in 0..hits.len() {
            for j in 0..hits.len() {
                let (newer, older) = (hits[i].chunk, hits[j].chunk);
                if i == j
                    || self.chunks[newer].at <= self.chunks[older].at
                    || self.chunks[newer].session == self.chunks[older].session
                        && self.chunks[newer].seq == self.chunks[older].seq
                {
                    continue;
                }
                let overlap = jaccard(&self.sets[newer], &self.sets[older]);
                if overlap >= 0.9 {
                    drop.insert(older);
                } else if overlap >= 0.5 && hits[j].superseded_by.is_none() {
                    hits[j].superseded_by = Some(newer);
                    hits[j].score *= 0.5;
                }
            }
        }
        hits.retain(|hit| !drop.contains(&hit.chunk));
        sort_hits(hits, &self.chunks);
    }

    /// The chunks of one turn, by chunk id (`session#seq`), a bare `#seq` in the newest session,
    /// or a tool call id.
    pub fn turn(&self, id: &str) -> Vec<&Chunk> {
        let id = id.trim();
        let base = id.split('.').next().unwrap_or(id);
        let newest = self
            .chunks
            .iter()
            .max_by_key(|chunk| chunk.at)
            .map(|chunk| chunk.session.clone())
            .unwrap_or_default();
        self.chunks
            .iter()
            .filter(|chunk| {
                chunk.call_id.as_deref() == Some(id)
                    || chunk.id == id
                    || chunk.id.split('.').next() == Some(base)
                    || base.starts_with('#')
                        && chunk.session == newest
                        && format!("#{}", chunk.seq) == base
            })
            .collect()
    }
}

fn sort_hits(hits: &mut [Hit], chunks: &[Chunk]) {
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(chunks[b.chunk].at.cmp(&chunks[a.chunk].at))
    });
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let shared = a.intersection(b).count();
    shared as f64 / (a.len() + b.len() - shared) as f64
}

/// Session logs in `dir`, newest first, within the scan budget.
pub fn session_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = entries
        .flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "jsonl"))
        .filter_map(|entry| {
            let meta = entry.metadata().ok()?;
            Some((meta.modified().ok()?, meta.len(), entry.path()))
        })
        .collect();
    files.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    let mut budget = MAX_SCAN_BYTES;
    files
        .into_iter()
        .take_while(|(_, size, _)| {
            let fits = *size <= budget;
            budget = budget.saturating_sub(*size);
            fits
        })
        .map(|(_, _, path)| path)
        .collect()
}

// ── packing ──────────────────────────────────────────────────────────

/// The part of `text` around the densest cluster of query terms, within `max_chars`.
fn focus(text: &str, terms: &HashSet<String>, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.trim().to_string();
    }
    let lines: Vec<&str> = text.lines().collect();
    let weight = |line: &str| -> usize {
        tokenize(line)
            .iter()
            .filter(|token| terms.contains(*token))
            .count()
    };
    let weights: Vec<usize> = lines.iter().map(|line| weight(line)).collect();
    // Grow a window from every start line; keep the one covering the most matches.
    let mut best = (0usize, 0usize, 0usize); // (score, start, end)
    for start in 0..lines.len() {
        let mut chars = 0;
        let mut score = 0;
        let mut end = start;
        while end < lines.len() && chars + lines[end].len() < max_chars {
            chars += lines[end].len() + 1;
            score += weights[end];
            end += 1;
        }
        if score > best.0 || end == start && start == 0 {
            best = (score, start, end.max(start + 1));
        }
    }
    let (_, start, end) = best;
    let mut out = String::new();
    if start > 0 {
        out.push_str("…\n");
    }
    let body = lines[start..end.min(lines.len())].join("\n");
    out.push_str(&clip(&body, max_chars));
    if end < lines.len() {
        out.push_str("\n…");
    }
    out
}

/// Render hits into at most `budget_tokens`, best first.
pub fn pack(index: &MemoryIndex, query: &Query, hits: &[Hit], budget_tokens: usize) -> String {
    if hits.is_empty() {
        return "No matching memory.".into();
    }
    let terms: HashSet<String> = query.terms.iter().cloned().collect();
    let per_hit = (budget_tokens * 4 / hits.len().max(1)).clamp(400, 2_400);
    let mut out = String::new();
    let mut used = 0;
    let mut shown = 0;
    for hit in hits {
        let chunk = &index.chunks[hit.chunk];
        let note = hit
            .superseded_by
            .map(|newer| format!(" · superseded by {}", index.chunks[newer].id))
            .unwrap_or_default();
        let call = chunk
            .call_id
            .as_deref()
            .map(|id| format!(" · {id}"))
            .unwrap_or_default();
        let block = format!(
            "[{} · {} · {}{call}{note}]\n{}\n\n",
            chunk.id,
            format_time(chunk.at),
            chunk.label,
            focus(&chunk.text, &terms, per_hit)
        );
        let cost = estimate_tokens(&block);
        if used + cost > budget_tokens && shown > 0 {
            break;
        }
        used += cost;
        shown += 1;
        out.push_str(&block);
    }
    if shown < hits.len() {
        out.push_str(&format!(
            "({} more match(es) not shown; narrow the query or recall one by id.)\n",
            hits.len() - shown
        ));
    }
    out.trim_end().to_string()
}

/// Search `dir` and pack the answer: the whole recall pipeline in one call.
pub fn recall(dir: &Path, text: &str, limit: usize, budget_tokens: usize) -> String {
    let index = MemoryIndex::load(dir);
    if index.is_empty() {
        return "Memory is empty: no saved sessions for this project yet.".into();
    }
    let now = crate::model::unix_now();
    let query = parse_query(text, now);
    let hits = index.search(&query, now, limit);
    pack(&index, &query, &hits, budget_tokens)
}

/// The full text of one archived turn.
pub fn recall_id(dir: &Path, id: &str, budget_tokens: usize) -> String {
    let index = MemoryIndex::load(dir);
    let chunks = index.turn(id);
    let Some(first) = chunks.first() else {
        return format!("No archived turn with id {id}.");
    };
    // Windows overlap; the unsplit turn is rebuilt from the session.
    let text = if chunks.len() == 1 {
        first.text.clone()
    } else {
        let events = read_events(&dir.join(format!("{}.jsonl", first.session)));
        session_turns(&first.session, &events)
            .into_iter()
            .find(|turn| turn.seq == first.seq)
            .map(|turn| turn.text)
            .unwrap_or_else(|| first.text.clone())
    };
    format!(
        "[{}#{} · {} · {}]\n{}",
        first.session,
        first.seq,
        format_time(first.at),
        first.label,
        truncate_middle(&text, budget_tokens)
    )
}

// ── tool ─────────────────────────────────────────────────────────────

pub fn recall_tool_spec() -> ToolSpec {
    ToolSpec::new(
        "recall",
        "Search this project's memory: every earlier session and every turn compacted out of \
         this one. Returns the best-matching excerpts, newest facts first. Mention dates (\
         \"yesterday\", \"last week\", \"2026-12-03\") or \"latest\" to anchor the search. Pass \
         `id` (a turn id like `1765400000-s_ab#42`, or a tool call id from a cleared result) to \
         read one archived turn in full.",
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in words or identifiers."},
                "id": {"type": "string", "description": "Read one archived turn instead of searching."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "description": "Max excerpts (default 6)."}
            }
        }),
    )
    .with_permission(Permission::Allow)
    .with_read_only(true)
}

/// Executes `recall` against one project's session directory.
pub struct MemoryTool {
    pub dir: PathBuf,
    pub budget_tokens: usize,
}

impl MemoryTool {
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            budget_tokens: 2_500,
        }
    }
}

impl ToolExecutor for MemoryTool {
    fn execute(&mut self, call: &ToolCall) -> Result<String, String> {
        let args = &call.arguments;
        if let Some(id) = args
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.trim().is_empty())
        {
            return Ok(recall_id(&self.dir, id, self.budget_tokens * 2));
        }
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|query| !query.is_empty())
            .ok_or("pass `query` (what to look for) or `id` (a turn to read)")?;
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(6)
            .clamp(1, 20) as usize;
        Ok(recall(&self.dir, query, limit, self.budget_tokens))
    }
}

/// What the system prompt says about memory, given the archive location and whether the
/// `recall` tool is present.
pub fn memory_note(archive: &Path, sessions: usize, recall_tool: bool) -> String {
    let lookup = if recall_tool {
        "Use the `recall` tool to search it (it is cheap; use it before asking the user to \
         repeat something or redoing an investigation)."
    } else {
        "Search it with `arh recall \"query\"` (or `arh recall --id ID` for one turn)."
    };
    format!(
        "Project memory: {sessions} earlier session(s) of this project, plus any turn compacted \
         out of this one, are archived at $ARH_ARCHIVE ({}). {lookup} Each session is also a \
         plain-text `.md` file there with one `## #seq · time · role` header per turn, so for \
         questions that need many sessions you can grep it, or fan a question out over files with \
         `ls \"$ARH_ARCHIVE\"/*.md | arh -p --no-tools --map \"question\"` and combine the \
         answers. The archive is read-only history: prefer what the workspace says now when they \
         disagree.",
        archive.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(seq: u64, at: u64, kind: EventKind) -> Event {
        Event { seq, at, kind }
    }

    fn sample(at: u64) -> Vec<Event> {
        vec![
            event(
                1,
                at,
                EventKind::UserMessage {
                    text: "The parser must treat ^ as right-associative.".into(),
                },
            ),
            event(
                2,
                at + 10,
                EventKind::ToolCall {
                    call_id: "call_1".into(),
                    tool: "bash".into(),
                    arguments: json!({"command": "pytest tests/test_parser.py"}),
                },
            ),
            event(
                3,
                at + 20,
                EventKind::ToolResult {
                    call_id: "call_1".into(),
                    tool: "bash".into(),
                    ok: false,
                    output: "FAILED test_power_assoc - assert 64 == 512".into(),
                    truncated: false,
                },
            ),
        ]
    }

    #[test]
    fn tokenizes_identifiers_and_drops_stopwords() {
        let tokens = tokenize("The parseExpr in parse_tokens fails");
        assert!(tokens.contains(&"parseexpr".to_string()));
        assert!(tokens.contains(&"expr".to_string()));
        assert!(tokens.contains(&"parse_token".to_string()));
        assert!(tokens.contains(&"token".to_string()));
        assert!(tokens.contains(&"fail".to_string()));
        assert!(!tokens.contains(&"the".to_string()));
    }

    #[test]
    fn finds_tool_output_by_content_and_reads_it_by_call_id() {
        let dir = std::env::temp_dir().join(new_dir("mem-find"));
        fs::create_dir_all(&dir).unwrap();
        let log = SessionLog {
            events: sample(1_000_000),
        };
        save_session(&log, &dir.join("100-s_a.jsonl")).unwrap();
        assert!(dir.join("100-s_a.md").exists());
        let found = recall(&dir, "power associativity test failure", 5, 1_000);
        assert!(found.contains("assert 64 == 512"), "{found}");
        assert!(found.contains("call_1"), "{found}");
        let full = recall_id(&dir, "call_1", 1_000);
        assert!(full.contains("pytest tests/test_parser.py"), "{full}");
        let by_seq = recall_id(&dir, "#1", 1_000);
        assert!(by_seq.contains("right-associative"), "{by_seq}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn newer_facts_supersede_older_ones() {
        let mut index = MemoryIndex::new();
        index.add_events(
            "old",
            &[event(
                1,
                1_000,
                EventKind::UserMessage {
                    text: "The staging database host is db-old.internal port 5432".into(),
                },
            )],
        );
        index.add_events(
            "new",
            &[event(
                1,
                9_000_000,
                EventKind::UserMessage {
                    text: "The staging database host is db-new.internal port 5432 now".into(),
                },
            )],
        );
        let query = parse_query("staging database host", 9_000_100);
        let hits = index.search(&query, 9_000_100, 5);
        assert_eq!(index.chunks[hits[0].chunk].session, "new");
        let older = hits
            .iter()
            .find(|hit| index.chunks[hit.chunk].session == "old")
            .unwrap();
        assert!(older.superseded_by.is_some());
    }

    #[test]
    fn date_anchors_select_the_window() {
        let now = Local
            .with_ymd_and_hms(2026, 12, 10, 12, 0, 0)
            .single()
            .unwrap()
            .timestamp() as u64;
        let query = parse_query("what did we change yesterday", now);
        let (start, end) = query.window.unwrap();
        assert!(end - start == DAY && end <= now);
        assert!(!query.terms.contains(&"yesterday".to_string()));
        assert!(query.terms.contains(&"change".to_string()));
        let iso = parse_query("tests on 2026-12-03", now);
        assert!(iso.window.is_some());
        assert_eq!(iso.terms, vec!["test".to_string()]);
        let latest = parse_query("latest api key setting", now);
        assert!(latest.recency && latest.window.is_none());
        // "may" is a verb far more often than a month.
        assert!(parse_query("we may need a cache", now).window.is_none());
        // A date-only query matches by time alone.
        let mut index = MemoryIndex::new();
        index.add_events(
            "s",
            &[event(
                1,
                now - DAY / 2 - 3_600 * 6,
                EventKind::UserMessage {
                    text: "refactor everything".into(),
                },
            )],
        );
        let hits = index.search(&parse_query("yesterday", now), now, 3);
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn long_turns_split_and_pack_within_budget() {
        let mut index = MemoryIndex::new();
        let mut text = String::new();
        for i in 0..400 {
            text.push_str(&format!("line {i} ordinary log output\n"));
        }
        text.push_str("ERROR: checksum mismatch in segment 17\n");
        index.add_events("s", &[event(1, 100, EventKind::UserMessage { text })]);
        assert!(index.len() > 3);
        let query = parse_query("checksum mismatch", 200);
        let hits = index.search(&query, 200, 4);
        let packed = pack(&index, &query, &hits, 300);
        assert!(packed.contains("checksum mismatch"), "{packed}");
        assert!(
            estimate_tokens(&packed) < 450,
            "{}",
            estimate_tokens(&packed)
        );
    }

    #[test]
    fn tolerates_a_torn_last_line() {
        let dir = std::env::temp_dir().join(new_dir("mem-torn"));
        fs::create_dir_all(&dir).unwrap();
        let log = SessionLog { events: sample(5) };
        let mut raw = log.to_jsonl().unwrap();
        raw.push_str("{\"seq\": 9, \"at\": 1, \"kind\"");
        fs::write(dir.join("1-s.jsonl"), raw).unwrap();
        assert_eq!(read_events(&dir.join("1-s.jsonl")).len(), 3);
        fs::remove_dir_all(&dir).unwrap();
    }

    fn new_dir(prefix: &str) -> String {
        crate::model::new_id(prefix)
    }
}
