//! Wide chat companion. Reads only events already in memory. File tools and
//! shell commands are evidence of activity, not proof of the resulting diff.
use super::{
    app::App,
    dusk,
    theme::Theme,
    transcript::{Block, ToolDisplay, ToolState, clip_width},
    view::{line_with_end, row},
};
use harness_tui::glyphs::tokens;
use ratatui::{
    Frame,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::Paragraph,
};

fn pair(label: &str, value: String, width: usize, t: Theme) -> Line<'static> {
    line_with_end(
        vec![Span::styled(label.to_string(), Style::default().fg(t.dim))],
        vec![Span::styled(value, Style::default().fg(t.text))],
        width,
    )
}

fn heading(title: &str, t: Theme) -> Line<'static> {
    Line::styled(
        title.to_string(),
        Style::default().fg(t.heading).add_modifier(Modifier::BOLD),
    )
}

fn item_line(
    icon: &'static str,
    detail: &str,
    state: ToolState,
    width: usize,
    t: Theme,
) -> Line<'static> {
    let color = match state {
        ToolState::Ok => t.ok,
        ToolState::Failed => t.err,
        ToolState::Denied | ToolState::Running => t.warn,
    };
    let symbol = match state {
        ToolState::Ok => icon,
        ToolState::Failed => "✗",
        ToolState::Denied => "×",
        ToolState::Running => "·",
    };
    let text = detail
        .chars()
        .take(width + 1)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>();
    Line::from(vec![
        Span::styled(format!("{symbol} "), Style::default().fg(color)),
        Span::styled(
            clip_width(&text, width.saturating_sub(2)),
            Style::default().fg(t.text),
        ),
    ])
}

fn activity(app: &App, width: usize, t: Theme) -> Vec<Line<'static>> {
    let mut files = Vec::new();
    let mut commands = Vec::new();
    let mut desktop_actions = Vec::new();
    let mut plan = None;
    let reviewed = match &app.change_summary {
        Some(super::review::Summary::Ready(changes)) if !app.running => &changes.files[..],
        _ => &[],
    };
    let mut tools = 0;
    let mut failed = 0;
    for block in app.blocks.iter().rev() {
        let Block::Tool(tool) = block else {
            continue;
        };
        tools += 1;
        let state = tool.display_state();
        if state == ToolState::Failed {
            failed += 1;
        }
        if app.tool_display == ToolDisplay::Hidden {
            continue;
        }
        match tool.name.as_str() {
            "computer_screenshot" | "computer" if desktop_actions.len() < 4 => {
                let label = if tool.name == "computer" {
                    crate::cua::input_summary(&tool.args)
                } else {
                    match crate::cua::screenshot_delay(&tool.args) {
                        Ok(0) => "Screenshot".into(),
                        Ok(ms) => format!("Screenshot · {ms} ms"),
                        Err(_) => "Invalid screenshot".into(),
                    }
                };
                desktop_actions.push(item_line("✓", &label, state, width, t));
            }
            "bash" | "shell" if commands.len() < 5 => {
                if let Some(command) = tool.args["command"].as_str() {
                    commands.push(item_line("✓", command, state, width, t));
                }
            }
            "read_file" | "write_file" | "edit_file" | "replace_lines" if files.len() < 6 => {
                if let Some(path) = tool.args["path"].as_str()
                    && !files.iter().any(|(p, _)| *p == path)
                    && !reviewed.iter().take(6).any(|file| file.path == path)
                {
                    let icon = match tool.name.as_str() {
                        "write_file" => "+",
                        "edit_file" | "replace_lines" => "~",
                        _ => "·",
                    };
                    files.push((path, item_line(icon, path, state, width, t)));
                }
            }
            "todo_write" if plan.is_none() && state == ToolState::Ok => {
                plan = tool.args["todos"].as_array()
            }
            _ => {}
        }
    }
    let mut lines = Vec::new();
    if let Some(goal) = &app.goal {
        lines.push(heading(if goal.paused { "Goal paused" } else { "Goal" }, t));
        lines.extend(
            super::markdown::hard_wrap(&goal.objective, width)
                .into_iter()
                .take(3)
                .map(Line::from),
        );
        lines.push(Line::default());
    }
    if !desktop_actions.is_empty() {
        lines.push(heading("Desktop activity", t));
        lines.extend(desktop_actions);
        lines.push(Line::default());
    }
    if let Some(plan) = plan {
        lines.push(heading("Plan", t));
        for item in plan.iter().take(5) {
            let (icon, state) = match item["status"].as_str() {
                Some("completed") => ("✓", ToolState::Ok),
                Some("in_progress") => ("›", ToolState::Running),
                _ => ("·", ToolState::Running),
            };
            lines.push(item_line(
                icon,
                item["content"].as_str().unwrap_or(""),
                state,
                width,
                t,
            ));
        }
        lines.push(Line::default());
    }
    if !commands.is_empty() {
        lines.push(heading("Recent commands", t));
        lines.extend(commands);
        lines.push(Line::default());
    }
    if !files.is_empty() {
        lines.push(heading("File activity", t));
        lines.extend(files.into_iter().map(|(_, line)| line));
        lines.push(Line::default());
    }
    if tools > 0 {
        let total = if failed > 0 {
            format!("{tools} · {failed} failed")
        } else {
            tools.to_string()
        };
        lines.push(pair("Tool calls", total, width, t));
    }
    lines
}

/// All side panel clicks resolve through rectangles from the last frame. A
/// picker, completion, search or approval takes precedence over these targets.
#[derive(Clone)]
pub enum Action {
    Command(&'static str),
    Prompt(usize),
    Review(String),
    File(String),
}

impl Action {
    pub fn activate(self, app: &mut App) {
        if app.editor.entering_key() {
            return;
        }
        match self {
            Self::Command(name) => app.command(name),
            Self::Review(path) => app.review_path("", Some(path)),
            Self::Prompt(index) => {
                app.jump_to = Some(index);
                app.selection = None;
            }
            Self::File(path) => super::home::append_draft(app, &format!("@{path} ")),
        }
    }
}

fn button(
    frame: &mut Frame,
    app: &mut App,
    area: Rect,
    label: &str,
    key: &str,
    command: &'static str,
) {
    let t = app.theme;
    let color = if command == "review" {
        t.accent
    } else {
        t.text
    };
    let line = line_with_end(
        vec![Span::styled(label.to_string(), Style::default().fg(color))],
        vec![Span::styled(key.to_string(), Style::default().fg(t.dim))],
        area.width as usize,
    );
    frame.render_widget(line, area);
    app.side_rows.push((area, Action::Command(command)));
}

fn navigation(frame: &mut Frame, app: &mut App, area: Rect) {
    let t = app.theme;
    let dim = Style::default().fg(t.dim);
    let width = area.width as usize;
    let desktop = app.desktop_only().is_some();
    frame.render_widget(
        heading(if desktop { "Conversation" } else { "Workspace" }, t),
        row(area, area.y),
    );
    let mut y = area.y + 2;
    let step = if area.height >= 33 { 2 } else { 1 };
    for (label, key, command) in [
        ("New chat", "/new", "new"),
        ("Resume", "/resume", "resume"),
        ("Find in chat", "ctrl+f", "find"),
    ] {
        button(frame, app, row(area, y), label, key, command);
        y += step;
    }

    let bottom = area.bottom() - 3 * step;
    let prompts: Vec<_> = app
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(i, block)| {
            if let Block::User(text) = block {
                Some((i, text))
            } else {
                None
            }
        })
        .collect();
    if !prompts.is_empty() {
        y += 1;
        let title = line_with_end(
            heading("Prompts", t).spans,
            vec![Span::styled("alt+↑↓", dim)],
            width,
        );
        frame.render_widget(title, row(area, y));
        y += 2;
        let slots = usize::from((bottom.saturating_sub(y + 2) / 2).clamp(3, 12));
        let active = prompts
            .iter()
            .position(|(i, _)| Some(*i) == app.active_prompt)
            .unwrap_or(0);
        let first = active
            .saturating_sub(slots / 2)
            .min(prompts.len().saturating_sub(slots));
        for (n, (index, text)) in prompts.iter().enumerate().skip(first).take(slots) {
            let rect = row(area, y);
            let current = app.active_prompt == Some(*index);
            let label = format!("{:02}  ", n + 1);
            let name = text.lines().next().unwrap_or("").trim();
            let name = if name.starts_with("/key ") {
                "/key"
            } else {
                name
            };
            let line = Line::from(vec![
                Span::styled(label.clone(), if current { dim.fg(t.accent) } else { dim }),
                Span::styled(
                    clip_width(name, width.saturating_sub(label.len())),
                    if current { dim.fg(t.text) } else { dim },
                ),
            ]);
            frame.render_widget(
                Paragraph::new(line).style(if current {
                    Style::default().bg(t.surface)
                } else {
                    Style::default()
                }),
                rect,
            );
            app.side_rows.push((rect, Action::Prompt(*index)));
            y += 1;
        }
        y += 1;
    }
    if desktop && bottom >= y + 5 {
        frame.render_widget(heading("Desktop access", t), row(area, y + 1));
        button(frame, app, row(area, y + 3), "Status", "/cua", "cua");
        button(
            frame,
            app,
            row(area, y + 4),
            "Permissions",
            "/approve",
            "approve",
        );
        if !app.running && bottom >= y + 6 {
            button(
                frame,
                app,
                row(area, y + 5),
                "Disconnect",
                "/cua off",
                "cua off",
            );
        }
    } else if !desktop && bottom >= y + 5 {
        let files = super::home::project_files(&app.files, (bottom - y - 4).min(7) as usize);
        if !files.is_empty() {
            y += 1;
            frame.render_widget(heading("Attach a file", t), row(area, y));
            y += 2;
            for path in files {
                let rect = row(area, y);
                frame.render_widget(
                    Line::from(vec![
                        Span::styled("@", Style::default().fg(t.accent)),
                        Span::styled(super::home::path_label(&path, width - 1), dim),
                    ]),
                    rect,
                );
                app.side_rows.push((rect, Action::File(path)));
                y += 1;
            }
        }
    }
    for (i, (label, key, command)) in [
        ("Model", "/model", "model"),
        ("Theme", "/theme", "theme"),
        ("Settings", "/settings", "settings"),
    ]
    .into_iter()
    .enumerate()
    {
        button(
            frame,
            app,
            row(area, bottom + step * i as u16),
            label,
            key,
            command,
        );
    }
}

pub fn draw(frame: &mut Frame, app: &mut App, columns: super::view::Columns) {
    let t = app.theme;
    for (panel, is_left) in [(columns.left, true), (columns.right, false)] {
        let Some(area) = panel else { continue };
        let x = if is_left {
            area.right() + 1
        } else {
            area.x - 2
        };
        for y in area.y..area.bottom() {
            frame.render_widget(
                Span::styled("│", Style::default().fg(t.border)),
                Rect::new(x, y, 1, 1),
            );
        }
        if is_left {
            navigation(frame, app, area);
        } else {
            session(frame, app, area, columns.left.is_none());
        }
    }
}

pub(super) fn change_line(
    file: &crate::checkpoint::Change,
    width: usize,
    t: Theme,
) -> Line<'static> {
    let stats = match file.lines {
        Some((add, del)) => vec![
            Span::styled(format!("+{add} "), Style::default().fg(t.add)),
            Span::styled(format!("−{del}"), Style::default().fg(t.del)),
        ],
        None => vec![Span::styled("binary", Style::default().fg(t.dim))],
    };
    let room = width.saturating_sub(1 + stats.iter().map(Span::width).sum::<usize>());
    line_with_end(
        vec![Span::styled(
            super::home::path_label(&file.path, room),
            Style::default().fg(t.text),
        )],
        stats,
        width,
    )
}

/// Use the illustration's space for live evidence while a search runs. The
/// conversation, input and context rows keep their normal widths.
fn search(job: &super::app::ImproveJob, width: usize, t: Theme) -> Vec<Line<'static>> {
    let dim = Style::default().fg(t.dim);
    let mut lines = vec![line_with_end(
        heading(
            if job.compare {
                "Comparison"
            } else {
                "Harness search"
            },
            t,
        )
        .spans,
        vec![Span::styled("status ↗", dim)],
        width,
    )];
    if let Some((id, name, total, done, passed)) = &job.evaluating {
        lines.push(pair(
            &format!("{} {id}", job.split),
            format!("{done}/{total}"),
            width,
            t,
        ));
        let filled = (*done as usize * width) / (*total as usize).max(1);
        let filled = filled.min(width);
        lines.push(Line::from(vec![
            Span::styled("━".repeat(filled), Style::default().fg(t.accent)),
            Span::styled("─".repeat(width - filled), Style::default().fg(t.border)),
        ]));
        let counts = format!("{passed}✓  {}✗", done.saturating_sub(*passed));
        lines.push(pair(
            &clip_width(name, width.saturating_sub(counts.len() + 1)),
            counts,
            width,
            t,
        ));
    } else {
        let phase = if job.phase.is_empty() {
            "starting"
        } else {
            &job.phase
        };
        lines.push(Line::styled(clip_width(phase, width), dim));
    }
    if let Some((round, total)) = job.round {
        lines.push(pair("Proposal round", format!("{round}/{total}"), width, t));
    }
    let usage = job.usage.live_totals();
    if !usage.is_empty() {
        lines.push(Line::styled(clip_width(&usage, width), dim));
    }
    lines.push(Line::default());
    lines
}

fn session(frame: &mut Frame, app: &mut App, area: Rect, single: bool) {
    let t = app.theme;
    let dim = Style::default().fg(t.dim);
    let width = area.width as usize;
    let mut y = area.y;
    if area.height >= 31 && t.illustrated() && app.improve.is_none() {
        let height = (area.width / 5).clamp(5, 9);
        dusk::draw(frame, Rect::new(area.x, y, area.width, height), 0, t);
        y += height + 1;
    }
    app.side_rows
        .push((row(area, y), Action::Command("sidebar")));
    let mut lines = vec![
        line_with_end(
            heading("Session", t).spans,
            vec![Span::styled("ctrl+b hide", dim)],
            width,
        ),
        Line::default(),
    ];
    if let Some(target) = app.agent.cua.as_ref() {
        app.side_rows
            .push((row(area, y + lines.len() as u16), Action::Command("cua")));
        lines.push(pair(
            "Sandbox",
            clip_width(target.name(), width.saturating_sub(9)),
            width,
            t,
        ));
        let access = target.access(app.agent.read_only);
        lines.push(pair(
            "Access",
            clip_width(access, width.saturating_sub(7)),
            width,
            t,
        ));
        lines.push(Line::default());
    }
    if let Some(job) = &app.improve {
        app.side_rows.push((
            row(area, y + lines.len() as u16),
            Action::Command("improve status"),
        ));
        lines.extend(search(job, width, t));
    }
    if let Some((used, limit)) = app.context.filter(|&(_, n)| n > 0) {
        let fraction = (used as f64 / limit as f64).clamp(0., 1.);
        let filled = (fraction * width as f64).round() as usize;
        let color = if fraction >= 0.85 { t.warn } else { t.tool };
        lines.push(pair(
            "Context",
            format!("{} / {}", tokens(used as u64), tokens(limit as u64)),
            width,
            t,
        ));
        lines.push(Line::from(vec![
            Span::styled("━".repeat(filled), Style::default().fg(color)),
            Span::styled("─".repeat(width - filled), Style::default().fg(t.border)),
        ]));
    }
    lines.push(pair("Input", tokens(app.usage.total_input()), width, t));
    if app.usage.cache_read_tokens > 0 {
        lines.push(pair(
            "Cached",
            tokens(app.usage.cache_read_tokens),
            width,
            t,
        ));
    }
    if app.usage.cache_write_tokens > 0 {
        lines.push(pair(
            "Cache write",
            tokens(app.usage.cache_write_tokens),
            width,
            t,
        ));
    }
    lines.push(pair("Output", tokens(app.usage.output_tokens), width, t));
    if app.incomplete_usage {
        lines.push(Line::styled("Partial usage", dim.fg(t.warn)));
    }
    lines.push(Line::default());
    let limit = area.bottom() - 4;
    if app.tool_display != ToolDisplay::Hidden
        && !app.running
        && let Some(super::review::Summary::Ready(changes)) = &app.change_summary
        && !changes.files.is_empty()
    {
        let total = changes.files.len();
        let title = if changes.truncated {
            format!("{total}+ files")
        } else if total == 1 {
            "1 file".into()
        } else {
            format!("{total} files")
        };
        lines.push(line_with_end(
            heading("Since prompt", t).spans,
            vec![Span::styled(title, dim)],
            width,
        ));
        for file in changes.files.iter().take(6) {
            let position = y + lines.len() as u16;
            if position >= limit {
                break;
            }
            app.side_rows
                .push((row(area, position), Action::Review(file.path.clone())));
            lines.push(change_line(file, width, t));
        }
        if total > 6 {
            lines.push(Line::styled(
                format!("+ {} more in /review", total - 6),
                dim,
            ));
        }
        lines.push(Line::default());
    }
    lines.extend(activity(app, width, t));

    let height = (lines.len() as u16).min(limit.saturating_sub(y));
    frame.render_widget(
        Paragraph::new(lines),
        Rect::new(area.x, y, area.width, height),
    );
    if single && app.desktop_only().is_some() && !app.running {
        button(
            frame,
            app,
            row(area, limit + 1),
            "Disconnect",
            "/cua off",
            "cua off",
        );
    } else if !app.running && !app.checkpoints.is_empty() {
        button(
            frame,
            app,
            row(area, limit + 1),
            "Review changes",
            "ctrl+r",
            "review",
        );
    }
    if let Some(job) = &app.improve {
        let (label, command) = if job.compare {
            ("Compare scores", "improve status")
        } else {
            ("Search insights", "improve insights")
        };
        button(frame, app, row(area, limit + 3), label, "↗", command);
    } else if single {
        button(
            frame,
            app,
            row(area, limit + 3),
            "Find in chat",
            "ctrl+f",
            "find",
        );
    } else {
        button(
            frame,
            app,
            row(area, limit + 3),
            "Context details",
            "/context",
            "context",
        );
    }
}
