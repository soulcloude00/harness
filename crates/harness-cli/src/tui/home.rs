//! A non-modal first run. Typing goes straight to the editor. The tour's only action
//! is to put an editable example there, even when the example would change a setting.
use ratatui::{
    Frame,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::Paragraph,
};

use super::{
    app::App,
    dusk,
    theme::Theme,
    transcript::clip_width,
    view::{draw_input, draw_status, header, line_with_end, row},
};
use harness_core::Protocol;

pub const STEPS: [&str; 3] = ["Start with a task", "Choose a model", "Review changes"];

pub fn example(page: usize, demo: bool) -> &'static str {
    match (page, demo) {
        (0, true) => "Survey the repo",
        (0, false) => "/plan Show me how to run this project's tests",
        (1, true) => "/endpoint",
        (1, false) => "/endpoint demo",
        _ => "/diff",
    }
}

fn tips(app: &App, width: usize, height: usize) -> Vec<Line<'static>> {
    let t = app.theme;
    let dim = Style::default().fg(t.dim);
    let accent = Style::default().fg(t.accent).add_modifier(Modifier::BOLD);
    let Some(page) = app.guide else {
        return vec![shortcuts(t, width).centered()];
    };
    let demo = app.spec.protocol == Protocol::Demo;
    let description = match (page, demo) {
        (0, true) => "Try the scripted demo locally. No account or API key needed.",
        (0, false) => "Describe a task, or start with /plan to review an approach before edits.",
        (1, true) => "Pick a provider with /endpoint, then choose a model with /model.",
        (1, false) => "Try the offline demo, or use /model to choose another model.",
        _ => "Check the Git diff with /diff. Use /revert to undo the last turn.",
    };
    let keys = if width >= 42 {
        "← → browse    enter insert    esc skip"
    } else if width >= 27 {
        "tab next  ↵ draft  esc skip"
    } else {
        "tab next   esc skip"
    };
    let mut lines = Vec::new();
    if height >= 2 {
        let title = format!("{}/{}  {}", page + 1, STEPS.len(), STEPS[page]);
        lines.push(Line::from(Span::styled(clip_width(&title, width), accent)).centered());
    }
    if height >= 4 && width >= description.len() {
        lines.push(Line::from(Span::styled(clip_width(description, width), dim)).centered());
    }
    if height >= 3 {
        let draft = format!("› {}", example(page, demo));
        lines.push(
            Line::from(Span::styled(
                clip_width(&draft, width),
                Style::default().fg(t.heading),
            ))
            .centered(),
        );
    }
    if height >= 5 {
        lines.push(Line::default());
    }
    lines.push(Line::from(Span::styled(clip_width(keys, width), dim)).centered());
    lines
}

fn shortcuts(t: Theme, width: usize) -> Line<'static> {
    let mut spans = Vec::new();
    let mut used = 0;
    let gap = if width >= 60 { "     " } else { "  " };
    for (key, label) in [
        ("F1", "quick start"),
        ("/", "commands"),
        ("@", "files"),
        ("!", "shell"),
    ] {
        let len = label.len() + key.len() + 1;
        if !spans.is_empty() {
            if used + gap.len() + len > width {
                break;
            }
            spans.push(Span::raw(gap));
            used += gap.len();
        }
        spans.push(Span::styled(
            key,
            Style::default().fg(t.heading).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            format!(" {label}"),
            Style::default().fg(t.dim),
        ));
        used += len;
    }
    Line::from(spans)
}

/// The same list drives keyboard focus, hit testing and rendering.
pub struct Shortcut {
    pub area: Rect,
    action: Action,
}

#[derive(Clone)]
enum Action {
    Open(&'static str),
    Draft(String),
}

pub fn activate(app: &mut App, index: usize) {
    app.home_focus = None;
    if app.editor.entering_key() || app.guide.is_some() || app.picker.is_some() {
        return;
    }
    if let Some(item) = app.home_rows.get(index) {
        match item.action.clone() {
            Action::Open(command) => app.command(command),
            Action::Draft(draft) => {
                let mut text = app.editor.text();
                if !text.is_empty() && !text.ends_with(char::is_whitespace) {
                    text.push(' ');
                }
                text.push_str(&draft);
                app.editor.set(&text);
            }
        }
    }
}

pub fn navigate(app: &mut App, key: crossterm::event::KeyCode) -> bool {
    use crossterm::event::KeyCode::*;
    let n = app.home_rows.len();
    if n == 0 || app.guide.is_some() {
        return false;
    }
    let current = app.home_focus.filter(|&i| i < n);
    app.home_focus = match (key, current) {
        (Tab, None) => Some(0),
        (BackTab, None) => Some(n - 1),
        (Tab | Down, Some(i)) => (i + 1 < n).then_some(i + 1),
        (BackTab | Up, Some(i)) => i.checked_sub(1),
        (Left | Right, Some(i)) => {
            let target = app.home_rows[i].area;
            app.home_rows
                .iter()
                .position(|a| a.area.x != target.x && a.area.y == target.y)
                .or_else(|| app.home_rows.iter().rposition(|a| a.area.x != target.x))
        }
        (Enter, Some(i)) => {
            activate(app, i);
            None
        }
        (Esc, Some(_)) => None,
        _ => {
            app.home_focus = None;
            return false;
        }
    };
    true
}

fn shortcut(
    frame: &mut Frame,
    app: &mut App,
    area: Rect,
    name: &str,
    detail: &str,
    action: Action,
) {
    let t = app.theme;
    let active = app.home_focus == Some(app.home_rows.len());
    let bg = if active { t.selected } else { t.canvas };
    let prefix = if active { "› " } else { "  " };
    let room = area.width.saturating_sub(3) as usize;
    let name = clip_width(name, room);
    let gap = if matches!(action, Action::Open(_)) {
        12usize
            .saturating_sub(unicode_width::UnicodeWidthStr::width(name.as_str()))
            .max(1)
    } else {
        1
    };
    let line = Line::from(vec![
        Span::styled(prefix, Style::default().fg(t.accent)),
        Span::styled(name, Style::default().fg(t.heading)),
        Span::raw(" ".repeat(gap)),
        Span::styled(
            detail.to_string(),
            Style::default().fg(if active { t.text } else { t.dim }),
        ),
    ]);
    frame.render_widget(Paragraph::new(line).style(Style::default().bg(bg)), area);
    app.home_rows.push(Shortcut { area, action });
}

fn launchers(frame: &mut Frame, app: &mut App, area: Rect, spacing: u16) {
    let t = app.theme;
    let gap = (area.width / 14).clamp(4, 14);
    let left_width = ((area.width - gap) as u32 * 2 / 5) as u16;
    let left = Rect::new(area.x + 1, area.y, left_width, 1);
    let right = Rect::new(
        left.right() + gap,
        area.y,
        area.width - left_width - gap - 2,
        1,
    );
    let section = |frame: &mut Frame, rect: Rect, title: &str| {
        frame.render_widget(
            Line::from(vec![
                Span::styled(
                    format!("{title}  "),
                    Style::default().fg(t.text).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    "─".repeat((rect.width as usize).saturating_sub(title.len() + 2)),
                    Style::default().fg(t.border),
                ),
            ]),
            rect,
        );
    };
    section(frame, left, "Quick actions");
    let offset = |i: usize| area.y + 2 + (i as u16) * spacing;
    for (i, (name, detail)) in [
        ("resume", "Continue a session"),
        ("model", "Choose a model"),
        ("theme", "Preview themes"),
        ("settings", "Preferences"),
    ]
    .into_iter()
    .enumerate()
    {
        shortcut(
            frame,
            app,
            row(left, offset(i)),
            &format!("/{name}"),
            detail,
            Action::Open(name),
        );
    }
    // Use only paths the existing @mention parser can consume as a single token.
    let mut files: Vec<_> = app
        .files
        .iter()
        .take(80)
        .filter(|path| !path.chars().any(|c| c.is_whitespace() || c.is_control()))
        .filter(|path| !path.ends_with([',', '.', ';', ':', ')', '?', '!']))
        .filter(|path| {
            !matches!(
                path.rsplit('.').next(),
                Some(
                    "lock" | "bin" | "zip" | "png" | "jpg" | "pdf" | "gif" | "mp4" | "woff" | "ttf"
                )
            )
        })
        .collect();
    files.sort_by_key(|s| match s.as_str() {
        "README.md" => 0,
        "AGENTS.md" => 1,
        "Cargo.toml" | "package.json" | "pyproject.toml" | "go.mod" | "Makefile" => 2,
        _ => 3,
    });
    let files: Vec<_> = files.into_iter().take(4).cloned().collect();
    if files.is_empty() {
        section(frame, right, "Draft a prompt");
        for (i, prompt) in [
            "Survey the repo",
            "Explain how this project is organized",
            "Find the test commands",
            "Review the current changes",
        ]
        .iter()
        .enumerate()
        {
            shortcut(
                frame,
                app,
                row(right, offset(i)),
                "›",
                prompt,
                Action::Draft((*prompt).to_string()),
            );
        }
    } else {
        section(frame, right, "Attach a file");
        for (i, file) in files.into_iter().enumerate() {
            shortcut(
                frame,
                app,
                row(right, offset(i)),
                &format!("@{file}"),
                "",
                Action::Draft(format!("@{file} ")),
            );
        }
    }
}

pub fn draw(frame: &mut Frame, app: &mut App, area: Rect, ms: u128) -> Rect {
    let t = app.theme;
    let h = area.height;
    let (lines, cursor) = app.editor.layout(area.width as usize - 6);
    let rows = lines.len().clamp(
        1,
        super::view::MAX_INPUT_ROWS.min(h.saturating_sub(7).max(1) as usize),
    ) as u16;
    let input_height = rows + 2;
    let gap = u16::from(h >= 17);
    let footer_gap = u16::from(h >= 10) + u16::from(h >= 24);
    let deck = area.width >= 86 && h >= 32;
    let spacing = if h >= 42 { 2 } else { 1 };
    let deck_height = if deck { 6 + 3 * spacing } else { 0 };
    let help = if h >= 22 && area.width >= 72 {
        5
    } else if h >= 10 {
        3
    } else {
        1
    };
    let controls =
        1 + gap + input_height + 1 + footer_gap + if deck { deck_height + 1 } else { help };
    let room = h.saturating_sub(controls);
    let art = if t.illustrated() && room >= 5 && area.width >= 28 {
        room.saturating_sub((room / 9).min(5))
            .min((area.width / 5).max(5))
    } else {
        0
    };
    let mut y = area.y + h.saturating_sub(controls + art) * 2 / 5;
    if art > 0 {
        let scene = Rect::new(area.x, y, area.width, art);
        dusk::draw(frame, scene, ms, t);
        y += art;
    }
    header(frame, app, row(area, y));
    y += 1 + gap;
    let input = Rect::new(area.x, y, area.width, input_height);
    draw_input(frame, app, input, &lines, cursor);
    y = input.bottom();
    draw_status(frame, app, row(area, y));
    y += 1 + footer_gap;
    let show_deck =
        deck && app.guide.is_none() && app.completion.is_none() && !app.editor.entering_key();
    if show_deck {
        launchers(frame, app, row(area, y), spacing);
        y += deck_height;
    } else {
        app.home_focus = None;
    }
    if deck && app.guide.is_some() {
        y += deck_height.saturating_sub(help) / 2;
    }
    let space = area.bottom().saturating_sub(y).min(help);
    let area = Rect::new(area.x, y.min(area.bottom()), area.width, space);
    if show_deck {
        let hint = if app.home_focus.is_some() {
            "↑ ↓ ← → move    ↵ select    esc return"
        } else {
            "tab select"
        };
        let left = shortcuts(t, area.width as usize);
        let line = line_with_end(
            left.spans,
            vec![Span::styled(hint, Style::default().fg(t.dim))],
            area.width as usize - 2,
        );
        frame.render_widget(line, Rect::new(area.x + 1, area.y, area.width - 2, space));
    } else if app.completion.is_none() {
        frame.render_widget(
            Paragraph::new(tips(app, area.width as usize, space as usize)),
            area,
        );
    }
    input
}

pub fn identity(app: &App, width: usize, path: &str) -> Line<'static> {
    let t = app.theme;
    let endpoint = if app.spec.protocol == Protocol::Demo {
        "Offline demo".to_owned()
    } else {
        app.spec.endpoint.clone()
    };
    let tag = if width > 44 {
        vec![Span::styled(endpoint, Style::default().fg(t.dim))]
    } else {
        Vec::new()
    };
    let room = width.saturating_sub(11 + tag.iter().map(Span::width).sum::<usize>());
    let name = if unicode_width::UnicodeWidthStr::width(path) > room {
        app.root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path)
    } else {
        path
    };
    line_with_end(
        vec![
            Span::styled(
                "◈ arh",
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled("   ", Style::default()),
            Span::styled(clip_width(name, room), Style::default().fg(t.text)),
        ],
        tag,
        width,
    )
}
