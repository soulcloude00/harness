//! Transcript blocks and how each one draws: user turns, markdown replies, tool cards with
//! diffs and previews, and notices.

use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use std::time::{Duration, Instant};

use serde_json::Value;
use unicode_width::UnicodeWidthStr;

use super::markdown::{self, hard_wrap, wrap};
use super::theme::Theme;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolState {
    /// Proposed; waiting to run (or for approval).
    Running,
    Ok,
    Failed,
    Denied,
}

#[derive(Clone, Debug)]
pub struct ToolBlock {
    pub call_id: String,
    pub name: String,
    pub args: Value,
    pub state: ToolState,
    pub output: String,
    pub started: Option<Instant>,
    pub finished: Option<Instant>,
}

impl ToolBlock {
    pub fn new(call_id: impl Into<String>, name: impl Into<String>, args: Value) -> Self {
        Self {
            call_id: call_id.into(),
            name: name.into(),
            args,
            state: ToolState::Running,
            output: String::new(),
            started: Some(Instant::now()),
            finished: None,
        }
    }

    pub fn finish(&mut self, state: ToolState, output: impl Into<String>) {
        self.state = state;
        self.output = output.into();
        self.finished = Some(Instant::now());
    }

    fn duration(&self, now: Instant) -> Option<Duration> {
        let started = self.started?;
        Some(
            self.finished
                .unwrap_or(now)
                .saturating_duration_since(started),
        )
    }
}

/// How much of each tool call the transcript shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolDisplay {
    /// Cards with diffs and output previews.
    Full,
    /// One line per call with a short result.
    Compact,
    /// Runs of calls collapse into a single summary line.
    Hidden,
}

impl ToolDisplay {
    pub fn label(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Compact => "compact",
            Self::Hidden => "hidden",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "full" => Some(Self::Full),
            "compact" => Some(Self::Compact),
            "hidden" | "off" => Some(Self::Hidden),
            _ => None,
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Full => Self::Compact,
            Self::Compact => Self::Hidden,
            Self::Hidden => Self::Full,
        }
    }
}

/// How long a finished tool keeps its completion flash.
const FLASH: Duration = Duration::from_millis(450);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Notice {
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
pub enum Block {
    Welcome {
        lines: Vec<(String, String)>,
    },
    User(String),
    Assistant(String),
    Tool(ToolBlock),
    Notice(Notice, String),
    /// Harness output (command results, help), rendered as indented markdown.
    Output(String),
}

/// Render context shared by every block.
pub struct Ctx<'a> {
    pub theme: &'a Theme,
    pub width: usize,
    pub expanded: bool,
    pub spinner: &'static str,
    pub now: Instant,
    /// Milliseconds on the animation clock (shimmer position).
    pub ms: u128,
    pub animations: bool,
    pub tools: ToolDisplay,
}

impl Block {
    /// Whether the rendered lines change over time (and so must not be cached).
    pub fn animated(&self, now: Instant, animations: bool) -> bool {
        match self {
            Block::Tool(tool) => {
                tool.state == ToolState::Running
                    || (animations
                        && tool
                            .finished
                            .is_some_and(|at| now.saturating_duration_since(at) < FLASH))
            }
            _ => false,
        }
    }

    pub fn render(&self, ctx: &Ctx) -> Vec<Line<'static>> {
        let t = ctx.theme;
        match self {
            Block::Welcome { lines } => welcome(lines, ctx),
            Block::User(text) => {
                let style = Style::default().fg(t.text);
                let mut out = Vec::new();
                for (index, line) in text.lines().enumerate() {
                    let first = if index == 0 {
                        vec![Span::styled(
                            "› ",
                            Style::default().fg(t.user).add_modifier(Modifier::BOLD),
                        )]
                    } else {
                        vec![Span::raw("  ")]
                    };
                    out.extend(wrap(
                        mention_spans(line, style, t),
                        ctx.width,
                        first,
                        vec![Span::raw("  ")],
                    ));
                }
                out
            }
            Block::Assistant(text) => assistant(text, ctx),
            Block::Tool(tool) => tool_card(tool, ctx),
            Block::Output(text) => markdown::render(text, ctx.width.saturating_sub(2), t)
                .into_iter()
                .map(|mut line| {
                    line.spans.insert(0, Span::raw("  "));
                    line
                })
                .collect(),
            Block::Notice(kind, text) => {
                let (mark, color) = match kind {
                    Notice::Info => ("· ", t.dim),
                    Notice::Warn => ("! ", t.warn),
                    Notice::Error => ("✗ ", t.err),
                };
                wrap(
                    vec![Span::styled(text.clone(), Style::default().fg(color))],
                    ctx.width,
                    vec![Span::styled(mark, Style::default().fg(color))],
                    vec![Span::raw("  ")],
                )
            }
        }
    }
}

/// Assistant markdown with a leading dot, indented under it.
pub fn assistant(text: &str, ctx: &Ctx) -> Vec<Line<'static>> {
    let body = markdown::render(text.trim_end(), ctx.width.saturating_sub(2), ctx.theme);
    body.into_iter()
        .enumerate()
        .map(|(index, mut line)| {
            let lead = if index == 0 {
                Span::styled("⏺ ", Style::default().fg(ctx.theme.text))
            } else {
                Span::raw("  ")
            };
            line.spans.insert(0, lead);
            line
        })
        .collect()
}

fn welcome(lines: &[(String, String)], ctx: &Ctx) -> Vec<Line<'static>> {
    let t = ctx.theme;
    let inner = ctx.width.saturating_sub(4).clamp(20, 72);
    let border = Style::default().fg(t.accent);
    let mut out = vec![Line::from(Span::styled(
        format!("╭{}╮", "─".repeat(inner + 2)),
        border,
    ))];
    let mut row = |spans: Vec<Span<'static>>| {
        let used: usize = spans.iter().map(|s| s.content.width()).sum();
        let mut line = vec![Span::styled("│ ", border)];
        line.extend(spans);
        line.push(Span::raw(" ".repeat(inner.saturating_sub(used))));
        line.push(Span::styled(" │", border));
        out.push(Line::from(line));
    };
    row(vec![
        Span::styled(
            "◈ ",
            Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled("arh", Style::default().add_modifier(Modifier::BOLD)),
        Span::styled("  research harness", Style::default().fg(t.dim)),
    ]);
    row(Vec::new());
    for (label, value) in lines {
        let value = clip_width(value, inner.saturating_sub(12));
        row(vec![
            Span::styled(format!("{label:<11} "), Style::default().fg(t.dim)),
            Span::raw(value),
        ]);
    }
    out.push(Line::from(Span::styled(
        format!("╰{}╯", "─".repeat(inner + 2)),
        border,
    )));
    out.push(Line::from(Span::styled(
        clip_width(
            "  / commands · @ attach files · esc interrupt · ctrl+o expand · ctrl+c quit",
            ctx.width,
        ),
        Style::default().fg(t.dim),
    )));
    out
}

/// Highlight `@path` mentions in a user line.
fn mention_spans(line: &str, base: Style, t: &Theme) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    for (index, word) in line.split(' ').enumerate() {
        if index > 0 {
            spans.push(Span::styled(" ", base));
        }
        if word.len() > 1 && word.starts_with('@') {
            spans.push(Span::styled(
                word.to_string(),
                Style::default().fg(t.accent),
            ));
        } else if !word.is_empty() {
            spans.push(Span::styled(word.to_string(), base));
        }
    }
    spans
}

/// Title like `Bash(cargo test)` for a tool call.
pub fn tool_title(name: &str, args: &Value) -> (String, String) {
    let field = |key: &str| {
        args.get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    match name {
        "shell" | "bash" => ("Bash".into(), field("command").replace('\n', " ⏎ ")),
        "read_file" => ("Read".into(), field("path")),
        "write_file" => ("Write".into(), field("path")),
        "edit_file" => ("Edit".into(), field("path")),
        "list_dir" => (
            "List".into(),
            Some(field("path"))
                .filter(|p| !p.is_empty())
                .unwrap_or_else(|| ".".into()),
        ),
        "glob" => ("Glob".into(), field("pattern")),
        "grep" => {
            let path = field("path");
            let target = if path.is_empty() {
                String::new()
            } else {
                format!(" in {path}")
            };
            ("Search".into(), format!("/{}/{target}", field("pattern")))
        }
        "todo_write" => ("Plan".into(), String::new()),
        other => (other.to_string(), clip_width(&args.to_string(), 80)),
    }
}

fn tool_card(tool: &ToolBlock, ctx: &Ctx) -> Vec<Line<'static>> {
    let t = ctx.theme;
    let flashing = ctx.animations
        && tool
            .finished
            .is_some_and(|at| ctx.now.saturating_duration_since(at) < FLASH);
    let (glyph, glyph_color) = match tool.state {
        ToolState::Running => (ctx.spinner, t.warn),
        ToolState::Ok if flashing => ("✓", t.ok),
        ToolState::Ok => ("⏺", t.ok),
        ToolState::Failed if flashing => ("✗", t.err),
        ToolState::Failed => ("⏺", t.err),
        ToolState::Denied => ("⏺", t.dim),
    };
    let (label, detail) = tool_title(&tool.name, &tool.args);
    let mut glyph_style = Style::default().fg(glyph_color);
    if flashing {
        glyph_style = glyph_style.add_modifier(Modifier::BOLD);
    }
    let mut header = vec![Span::styled(format!("{glyph} "), glyph_style)];
    let detail_text = if detail.is_empty() {
        String::new()
    } else {
        format!(
            "({})",
            clip_width(&detail, ctx.width.saturating_sub(label.width() + 16))
        )
    };
    if tool.state == ToolState::Running && ctx.animations {
        // A highlight sweeps across the title while the tool runs.
        let title = format!("{label}{detail_text}");
        header.extend(shimmer(&title, label.chars().count(), ctx.ms, t));
    } else {
        header.push(Span::styled(
            label,
            Style::default().add_modifier(Modifier::BOLD),
        ));
        if !detail_text.is_empty() {
            header.push(Span::styled(detail_text, Style::default().fg(t.dim)));
        }
    }
    if let Some(elapsed) = tool.duration(ctx.now)
        && (tool.state == ToolState::Running || elapsed >= Duration::from_secs(1))
    {
        header.push(Span::styled(
            format!(" {}", seconds(elapsed)),
            Style::default().fg(t.dim),
        ));
    }
    if ctx.tools == ToolDisplay::Compact {
        if let Some(summary) = compact_summary(tool) {
            let color = match tool.state {
                ToolState::Failed | ToolState::Denied => t.err,
                _ => t.dim,
            };
            header.push(Span::styled(
                format!(" · {summary}"),
                Style::default().fg(color),
            ));
        }
        return vec![Line::from(clip_spans(header, ctx.width))];
    }
    let mut out = wrap(header, ctx.width, Vec::new(), vec![Span::raw("  ")]);
    let body = tool_body(tool, ctx);
    let gutter = ctx.width.saturating_sub(5);
    for (index, line) in body.into_iter().enumerate() {
        let lead = if index == 0 { "  ⎿  " } else { "     " };
        let mut spans = vec![Span::styled(lead, Style::default().fg(t.dim))];
        // Body lines are pre-styled; clip rather than wrap to keep diffs aligned.
        spans.extend(clip_spans(line.spans, gutter));
        out.push(Line::from(spans));
    }
    out
}

/// A soft highlight travelling left to right across `text`; the first `bold` chars are bold.
fn shimmer(text: &str, bold: usize, ms: u128, t: &Theme) -> Vec<Span<'static>> {
    let chars: Vec<char> = text.chars().collect();
    let span = chars.len() as i64 + 10;
    let head = (ms / 40) as i64 % span - 5;
    chars
        .iter()
        .enumerate()
        .map(|(index, ch)| {
            let distance = (index as i64 - head).abs();
            let mut style = match distance {
                0 => Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
                1 | 2 => Style::default().fg(t.accent),
                _ if index < bold => Style::default(),
                _ => Style::default().fg(t.dim),
            };
            if index < bold {
                style = style.add_modifier(Modifier::BOLD);
            }
            Span::styled(ch.to_string(), style)
        })
        .collect()
}

fn seconds(duration: Duration) -> String {
    let secs = duration.as_secs_f64();
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else {
        format!(
            "{}m{:02}s",
            duration.as_secs() / 60,
            duration.as_secs() % 60
        )
    }
}

fn plural(count: usize, word: &str) -> String {
    if count == 1 {
        format!("1 {word}")
    } else {
        format!("{count} {word}s")
    }
}

/// The one-line result used by compact mode.
pub fn compact_summary(tool: &ToolBlock) -> Option<String> {
    let lines = |text: &str| text.lines().filter(|line| !line.trim().is_empty()).count();
    match tool.state {
        ToolState::Running => None,
        ToolState::Denied => Some("denied".into()),
        ToolState::Failed => Some(clip_width(
            tool.output.lines().next().unwrap_or("failed"),
            60,
        )),
        ToolState::Ok => Some(match tool.name.as_str() {
            "edit_file" => {
                let count = |key: &str| {
                    tool.args
                        .get(key)
                        .and_then(Value::as_str)
                        .map_or(0, |text| text.lines().count())
                };
                format!("+{} −{}", count("new_string"), count("old_string"))
            }
            "write_file" => plural(
                tool.args
                    .get("content")
                    .and_then(Value::as_str)
                    .map_or(0, |text| text.lines().count()),
                "line",
            ),
            "read_file" => plural(
                tool.output
                    .lines()
                    .filter(|line| !line.starts_with('['))
                    .count(),
                "line",
            ),
            "todo_write" => {
                let todos = tool.args.get("todos").and_then(Value::as_array);
                let done = todos.map_or(0, |todos| {
                    todos
                        .iter()
                        .filter(|todo| {
                            todo.get("status").and_then(Value::as_str) == Some("completed")
                        })
                        .count()
                });
                format!("{done}/{} done", todos.map_or(0, Vec::len))
            }
            "shell" | "bash" => {
                let code = tool
                    .output
                    .lines()
                    .find_map(|line| line.strip_prefix("exit: "))
                    .map(str::to_string)
                    .or_else(|| {
                        tool.output
                            .lines()
                            .last()
                            .and_then(|line| line.strip_prefix("[exit "))
                            .map(|rest| rest.trim_end_matches(']').to_string())
                    })
                    .unwrap_or_else(|| "?".into());
                format!("exit {code}")
            }
            _ => plural(lines(&tool.output), "line"),
        }),
    }
}

/// The line that stands in for a run of hidden tool calls.
pub fn hidden_summary(tools: &[&ToolBlock], ctx: &Ctx) -> Line<'static> {
    let t = ctx.theme;
    let mut names: Vec<String> = Vec::new();
    for tool in tools {
        let (label, _) = tool_title(&tool.name, &tool.args);
        if !names.contains(&label) {
            names.push(label);
        }
    }
    let failed = tools
        .iter()
        .filter(|tool| matches!(tool.state, ToolState::Failed | ToolState::Denied))
        .count();
    let mut spans = vec![
        Span::styled(
            "⏺ ",
            Style::default().fg(if failed > 0 { t.warn } else { t.ok }),
        ),
        Span::styled(
            format!(
                "Used {} tool{}",
                tools.len(),
                if tools.len() == 1 { "" } else { "s" }
            ),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" ({})", names.join(", ")),
            Style::default().fg(t.dim),
        ),
    ];
    if failed > 0 {
        spans.push(Span::styled(
            format!(" · {failed} failed"),
            Style::default().fg(t.err),
        ));
    }
    spans.push(Span::styled(
        " · ctrl+t to show",
        Style::default().fg(t.dim),
    ));
    Line::from(clip_spans(spans, ctx.width))
}

fn tool_body(tool: &ToolBlock, ctx: &Ctx) -> Vec<Line<'static>> {
    let t = ctx.theme;
    let limit = if ctx.expanded { 400 } else { 8 };
    let dim = Style::default().fg(t.dim);
    match tool.state {
        ToolState::Running => {
            if tool.name == "edit_file" || tool.name == "write_file" {
                return change_preview(tool, ctx, limit.min(12));
            }
            return Vec::new();
        }
        ToolState::Denied => {
            return vec![Line::from(Span::styled(
                first_line(&tool.output, "denied"),
                Style::default().fg(t.err),
            ))];
        }
        ToolState::Failed => {
            return capped(
                tool.output
                    .lines()
                    .map(|line| {
                        Line::from(Span::styled(line.to_string(), Style::default().fg(t.err)))
                    })
                    .collect(),
                limit.min(6),
                dim,
            );
        }
        ToolState::Ok => {}
    }
    match tool.name.as_str() {
        "edit_file" | "write_file" => change_preview(tool, ctx, limit),
        "read_file" => {
            let lines = tool
                .output
                .lines()
                .filter(|line| !line.starts_with('['))
                .count();
            vec![Line::from(Span::styled(format!("Read {lines} lines"), dim))]
        }
        "todo_write" => tool
            .args
            .get("todos")
            .and_then(Value::as_array)
            .map(|todos| {
                todos
                    .iter()
                    .map(|todo| {
                        let content = todo
                            .get("content")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        match todo.get("status").and_then(Value::as_str) {
                            Some("completed") => Line::from(Span::styled(
                                format!("☒ {content}"),
                                dim.add_modifier(Modifier::CROSSED_OUT),
                            )),
                            Some("in_progress") => Line::from(Span::styled(
                                format!("◐ {content}"),
                                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
                            )),
                            _ => Line::from(format!("☐ {content}")),
                        }
                    })
                    .collect()
            })
            .unwrap_or_default(),
        "shell" => shell_body(&tool.output, t, limit),
        "bash" => bash_body(&tool.output, t, limit),
        _ => capped(
            tool.output
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| Line::from(Span::styled(line.to_string(), dim)))
                .collect(),
            limit.min(if ctx.expanded { 400 } else { 5 }),
            dim,
        ),
    }
}

/// Parse the shell executor's `exit:/stdout:/stderr:` format into a compact view.
fn shell_body(output: &str, t: &Theme, limit: usize) -> Vec<Line<'static>> {
    let dim = Style::default().fg(t.dim);
    let mut exit = None;
    let mut lines = Vec::new();
    let mut section = "";
    for line in output.lines() {
        if let Some(code) = line.strip_prefix("exit: ") {
            exit = Some(code.trim().to_string());
            continue;
        }
        if line == "stdout:" || line == "stderr:" {
            section = line;
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        let style = if section == "stderr:" {
            Style::default().fg(t.warn)
        } else {
            dim
        };
        lines.push(Line::from(Span::styled(line.to_string(), style)));
    }
    let mut out = capped(lines, limit.min(if limit > 8 { 400 } else { 6 }), dim);
    match exit.as_deref() {
        Some("0") | None => {
            if out.is_empty() {
                out.push(Line::from(Span::styled("(no output)", dim)));
            }
        }
        Some(code) => out.push(Line::from(Span::styled(
            format!("exit {code}"),
            Style::default().fg(t.err),
        ))),
    }
    out
}

/// The flow harness's bash output: plain text ending in `[exit N]`.
fn bash_body(output: &str, t: &Theme, limit: usize) -> Vec<Line<'static>> {
    let dim = Style::default().fg(t.dim);
    let mut lines: Vec<&str> = output
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let status = lines
        .last()
        .filter(|line| line.starts_with("[exit ") || line.starts_with("[timed out"))
        .map(|line| line.to_string());
    if status.is_some() {
        lines.pop();
    }
    let mut out = capped(
        lines
            .into_iter()
            .map(|line| Line::from(Span::styled(line.to_string(), dim)))
            .collect(),
        limit.min(if limit > 8 { 400 } else { 6 }),
        dim,
    );
    match status.as_deref() {
        Some("[exit 0]") | None => {
            if out.is_empty() {
                out.push(Line::from(Span::styled("(no output)", dim)));
            }
        }
        Some(other) => out.push(Line::from(Span::styled(
            other.trim_matches(['[', ']']).to_string(),
            Style::default().fg(t.err),
        ))),
    }
    out
}

/// Diff for edits (`-` old, `+` new) and a head preview for writes.
fn change_preview(tool: &ToolBlock, ctx: &Ctx, limit: usize) -> Vec<Line<'static>> {
    let t = ctx.theme;
    let text = |key: &str| {
        tool.args
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    let del = Style::default().fg(t.del);
    let add = Style::default().fg(t.add);
    let mut lines = Vec::new();
    if tool.name == "edit_file" {
        let old = text("old_string");
        let new = text("new_string");
        let summary = format!(
            "{} line(s) removed, {} added",
            old.lines().count(),
            new.lines().count()
        );
        if tool.state == ToolState::Ok {
            lines.push(Line::from(Span::styled(
                summary,
                Style::default().fg(t.dim),
            )));
        }
        for line in old.lines() {
            lines.push(Line::from(Span::styled(format!("- {line}"), del)));
        }
        for line in new.lines() {
            lines.push(Line::from(Span::styled(format!("+ {line}"), add)));
        }
    } else {
        let content = text("content");
        lines.push(Line::from(Span::styled(
            format!("{} lines", content.lines().count()),
            Style::default().fg(t.dim),
        )));
        for line in content.lines() {
            lines.push(Line::from(Span::styled(format!("+ {line}"), add)));
        }
    }
    capped(lines, limit.max(4), Style::default().fg(t.dim))
}

fn capped(mut lines: Vec<Line<'static>>, limit: usize, dim: Style) -> Vec<Line<'static>> {
    if lines.len() > limit {
        let hidden = lines.len() - limit;
        lines.truncate(limit);
        lines.push(Line::from(Span::styled(
            format!("… +{hidden} lines (ctrl+o to expand)"),
            dim,
        )));
    }
    lines
}

fn first_line(text: &str, fallback: &str) -> String {
    text.lines()
        .next()
        .filter(|line| !line.trim().is_empty())
        .unwrap_or(fallback)
        .to_string()
}

/// Clip spans to `width` display columns with an ellipsis.
fn clip_spans(spans: Vec<Span<'static>>, width: usize) -> Vec<Span<'static>> {
    let mut out = Vec::new();
    let mut used = 0;
    for span in spans {
        let w = span.content.width();
        if used + w <= width {
            used += w;
            out.push(span);
            continue;
        }
        let room = width.saturating_sub(used).saturating_sub(1);
        let piece = hard_wrap(&span.content, room.max(1))
            .into_iter()
            .next()
            .unwrap_or_default();
        out.push(Span::styled(format!("{piece}…"), span.style));
        break;
    }
    out
}

pub fn clip_width(text: &str, width: usize) -> String {
    if text.width() <= width {
        return text.to_string();
    }
    let piece = hard_wrap(text, width.saturating_sub(1).max(1))
        .into_iter()
        .next()
        .unwrap_or_default();
    format!("{piece}…")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::markdown::plain;
    use serde_json::json;

    fn ctx(theme: &Theme) -> Ctx<'_> {
        Ctx {
            theme,
            width: 60,
            expanded: false,
            spinner: "⠾",
            now: Instant::now(),
            ms: 0,
            animations: false,
            tools: ToolDisplay::Full,
        }
    }

    fn tool(name: &str, args: Value, state: ToolState, output: &str) -> Block {
        Block::Tool(ToolBlock {
            call_id: "c".into(),
            name: name.into(),
            args,
            state,
            output: output.into(),
            started: None,
            finished: None,
        })
    }

    fn texts(block: &Block, theme: &Theme) -> Vec<String> {
        block.render(&ctx(theme)).iter().map(plain).collect()
    }

    #[test]
    fn edit_cards_show_a_diff() {
        let theme = Theme::default();
        let block = tool(
            "edit_file",
            json!({"path": "src/a.rs", "old_string": "let x = 1;", "new_string": "let x = 2;\nlet y = 3;"}),
            ToolState::Ok,
            "edited",
        );
        let lines = texts(&block, &theme);
        assert_eq!(lines[0], "⏺ Edit(src/a.rs)");
        assert_eq!(lines[1], "  ⎿  1 line(s) removed, 2 added");
        assert_eq!(lines[2], "     - let x = 1;");
        assert_eq!(lines[3], "     + let x = 2;");
        assert_eq!(lines[4], "     + let y = 3;");
    }

    #[test]
    fn shell_cards_summarise_output_and_exit_codes() {
        let theme = Theme::default();
        let block = tool(
            "shell",
            json!({"command": "cargo test"}),
            ToolState::Ok,
            "exit: 101\nstdout:\nrunning 3 tests\n\nstderr:\nerror: failed\n",
        );
        let lines = texts(&block, &theme);
        assert_eq!(lines[0], "⏺ Bash(cargo test)");
        assert_eq!(lines[1], "  ⎿  running 3 tests");
        assert_eq!(lines[2], "     error: failed");
        assert_eq!(lines[3], "     exit 101");
    }

    #[test]
    fn long_output_is_capped_until_expanded() {
        let theme = Theme::default();
        let output: String = (0..30).map(|i| format!("line {i}\n")).collect();
        let block = tool("grep", json!({"pattern": "x"}), ToolState::Ok, &output);
        let lines = texts(&block, &theme);
        assert!(
            lines
                .last()
                .unwrap()
                .contains("+25 lines (ctrl+o to expand)")
        );
        let expanded = Ctx {
            expanded: true,
            ..ctx(&theme)
        };
        assert_eq!(block.render(&expanded).len(), 31);
    }

    #[test]
    fn running_and_denied_states() {
        let theme = Theme::default();
        let running = tool("read_file", json!({"path": "a"}), ToolState::Running, "");
        assert!(running.animated(Instant::now(), false));
        assert_eq!(texts(&running, &theme), vec!["⠾ Read(a)"]);
        let denied = tool(
            "shell",
            json!({"command": "rm -rf /"}),
            ToolState::Denied,
            "rejected by policy",
        );
        assert_eq!(texts(&denied, &theme)[1], "  ⎿  rejected by policy");
    }

    #[test]
    fn user_and_assistant_blocks() {
        let theme = Theme::default();
        let user = Block::User("fix @src/main.rs please".into());
        assert_eq!(texts(&user, &theme), vec!["› fix @src/main.rs please"]);
        let reply = Block::Assistant("Done.\n\n- one".into());
        assert_eq!(texts(&reply, &theme), vec!["⏺ Done.", "  ", "  • one"]);
    }

    #[test]
    fn compact_mode_is_one_line_with_a_result() {
        let theme = Theme::default();
        let block = tool(
            "edit_file",
            json!({"path": "a.rs", "old_string": "a", "new_string": "b\nc"}),
            ToolState::Ok,
            "edited",
        );
        let compact = Ctx {
            tools: ToolDisplay::Compact,
            ..ctx(&theme)
        };
        let lines: Vec<String> = block.render(&compact).iter().map(plain).collect();
        assert_eq!(lines, vec!["⏺ Edit(a.rs) · +2 −1"]);
        let shell = tool(
            "bash",
            json!({"command": "make"}),
            ToolState::Ok,
            "built\n[exit 2]",
        );
        let lines: Vec<String> = shell.render(&compact).iter().map(plain).collect();
        assert_eq!(lines, vec!["⏺ Bash(make) · exit 2"]);
    }

    #[test]
    fn hidden_mode_summarises_runs_and_animations_flash() {
        let theme = Theme::default();
        let mut read = ToolBlock::new("1", "read_file", json!({"path": "a"}));
        read.finish(ToolState::Ok, "x");
        let mut edit = ToolBlock::new("2", "edit_file", json!({"path": "a"}));
        edit.finish(ToolState::Failed, "nope");
        let line = plain(&hidden_summary(&[&read, &edit], &ctx(&theme)));
        assert_eq!(
            line,
            "⏺ Used 2 tools (Read, Edit) · 1 failed · ctrl+t to show"
        );
        // A just-finished tool flashes a check when animations are on.
        let block = Block::Tool(read.clone());
        let animated = Ctx {
            animations: true,
            ..ctx(&theme)
        };
        assert!(block.animated(Instant::now(), true));
        assert!(plain(&block.render(&animated)[0]).starts_with("✓ Read"));
        assert!(!block.animated(Instant::now() + FLASH * 2, true));
        // A running tool's title shimmers but reads the same.
        let running = Block::Tool(ToolBlock::new("3", "shell", json!({"command": "ls"})));
        let first = plain(&running.render(&animated)[0]);
        assert!(first.starts_with("⠾ Bash(ls)"), "{first}");
    }
}
