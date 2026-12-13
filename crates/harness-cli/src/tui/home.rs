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

const DESKTOP_STEPS: [&str; 3] = [
    "Look at the screen",
    "Review permissions",
    "Return to coding",
];

pub fn example(app: &App, page: usize) -> &'static str {
    if app.desktop_only().is_some() {
        return match page {
            0 if app.spec.protocol == Protocol::Demo => "/endpoint",
            0 => "What windows are visible on the desktop?",
            1 => "/approve ask",
            _ => "/cua off",
        };
    }
    match (page, app.spec.protocol == Protocol::Demo) {
        (0, true) => "Survey the repo",
        (0, false) => "/plan Show me how to run this project's tests",
        (1, true) => "/endpoint",
        (1, false) => "/endpoint demo",
        _ => "/review",
    }
}

fn tips(app: &App, width: usize, height: usize) -> Vec<Line<'static>> {
    let t = app.theme;
    let dim = Style::default().fg(t.dim);
    let accent = Style::default().fg(t.accent).add_modifier(Modifier::BOLD);
    let Some(page) = app.guide else {
        return vec![shortcuts(app, width).centered()];
    };
    let demo = app.spec.protocol == Protocol::Demo;
    let desktop = app.desktop_only().is_some();
    let steps = if desktop { DESKTOP_STEPS } else { STEPS };
    let description = if desktop {
        match page {
            0 if demo => {
                "Choose a model that can see images and call tools. Demo uses scripted replies."
            }
            0 => "The model receives a screenshot of the sandbox. Keep private data out of view.",
            1 => "Ask for approval before sharing screens and sending input.",
            _ => "Disconnect without closing the sandbox. Return to your usual project tools.",
        }
    } else {
        match (page, demo) {
            (0, true) => "Try the scripted demo locally. No account or API key needed.",
            (0, false) => {
                "Describe a task, or start with /plan to review an approach before edits."
            }
            (1, true) => "Pick a provider with /endpoint, then choose a model with /model.",
            (1, false) => "Try the offline demo, or use /model to choose another model.",
            _ => "Use /review to inspect a turn. Use /revert to undo the last turn.",
        }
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
        let title = format!("{}/{}  {}", page + 1, steps.len(), steps[page]);
        lines.push(Line::from(Span::styled(clip_width(&title, width), accent)).centered());
    }
    if height >= 4 && width >= description.len() {
        lines.push(Line::from(Span::styled(clip_width(description, width), dim)).centered());
    }
    if height >= 3 {
        let draft = format!("› {}", example(app, page));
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

fn shortcuts(app: &App, width: usize) -> Line<'static> {
    let t = app.theme;
    let mut spans = Vec::new();
    let mut used = 0;
    let gap = if width >= 60 { "     " } else { "  " };
    let extra = if app.desktop_only().is_some() {
        [("/cua", "access"), ("/cua off", "disconnect")]
    } else {
        [("@", "files"), ("!", "shell")]
    };
    for (key, label) in [("F1", "quick start"), ("/", "commands")]
        .into_iter()
        .chain(extra)
    {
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
    if app.editor.entering_key() || app.picker.is_some() {
        return;
    }
    if let Some(item) = app.home_rows.get(index) {
        app.guide = None;
        match item.action.clone() {
            Action::Open(command) => app.command(command),
            Action::Draft(draft) => append_draft(app, &draft),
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
                .enumerate()
                .filter(|(_, a)| {
                    if key == Left {
                        a.area.x < target.x
                    } else {
                        a.area.x > target.x
                    }
                })
                .min_by_key(|(_, a)| (a.area.x.abs_diff(target.x), a.area.y.abs_diff(target.y)))
                .map(|(index, _)| index)
                .or(Some(i))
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

pub fn append_draft(app: &mut App, draft: &str) {
    let mut text = app.editor.text();
    if !text.is_empty() && !text.ends_with(char::is_whitespace) {
        text.push(' ');
    }
    text.push_str(draft);
    app.editor.set(&text);
}

pub fn project_files(paths: &[String], limit: usize) -> Vec<String> {
    // Use only paths the existing @mention parser can consume as a single token.
    let mut files: Vec<_> = paths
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
    files.into_iter().take(limit).cloned().collect()
}

pub fn path_label(path: &str, width: usize) -> String {
    use unicode_width::UnicodeWidthStr;
    if path.width() <= width {
        return path.into();
    }
    let mut parts = path.rsplit('/');
    let mut tail = parts.next().unwrap_or(path);
    if tail.width() + 2 > width {
        return clip_width(tail, width);
    }
    for parent in parts {
        let next = &path[path.len() - tail.len() - parent.len() - 1..];
        if next.width() + 2 > width {
            break;
        }
        tail = next;
    }
    format!("…/{tail}")
}

fn section(frame: &mut Frame, t: Theme, rect: Rect, title: &str) {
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
}

fn quick_actions(frame: &mut Frame, app: &mut App, area: Rect, step: u16) {
    section(frame, app.theme, area, "Quick actions");
    for (i, (name, detail, short)) in [
        ("resume", "Continue a session", "Resume chat"),
        ("model", "Choose a model", "Model"),
        ("theme", "Preview themes", "Appearance"),
        ("settings", "Preferences", "Preferences"),
    ]
    .into_iter()
    .enumerate()
    {
        shortcut(
            frame,
            app,
            row(area, area.y + 2 + (i as u16) * step),
            &format!("/{name}"),
            if area.width >= 34 { detail } else { short },
            Action::Open(name),
        );
    }
}

fn examples(frame: &mut Frame, app: &mut App, area: Rect, step: u16) {
    section(frame, app.theme, area, "Draft a prompt");
    let tasks = if let Some(target) = app.desktop_only() {
        if app.spec.protocol == Protocol::Demo {
            ["/endpoint", "/model", "/cua status"]
        } else if target.view_only(app.agent.read_only) {
            [
                "What windows are visible?",
                "Read the current message on screen",
                "Describe the controls in the active window",
            ]
        } else {
            [
                "What windows are visible?",
                "Open a text editor and leave it unsaved",
                "Show me the applications menu",
            ]
        }
    } else if app.spec.protocol == Protocol::Demo {
        [
            "Survey the repo",
            "/plan Show me how to run the tests",
            "/swarm demo",
        ]
    } else {
        [
            "Explain how this project is organized",
            "/plan Find the tests for the main workflow",
            "Review the latest changes and flag any risks",
        ]
    };
    for (i, prompt) in tasks.iter().enumerate() {
        shortcut(
            frame,
            app,
            row(area, area.y + 2 + (i as u16) * step),
            "›",
            prompt,
            Action::Draft((*prompt).into()),
        );
    }
}

fn attachments(frame: &mut Frame, app: &mut App, area: Rect, step: u16) {
    if app.desktop_only().is_some() {
        section(frame, app.theme, area, "Desktop access");
        for (i, (name, detail)) in [
            ("cua", "Status"),
            ("approve", "Permissions"),
            ("cua off", "Disconnect"),
        ]
        .into_iter()
        .enumerate()
        {
            shortcut(
                frame,
                app,
                row(area, area.y + 2 + (i as u16) * step),
                &format!("/{name}"),
                detail,
                Action::Open(name),
            );
        }
        return;
    }
    let files = project_files(&app.files, 4);
    if files.is_empty() {
        section(frame, app.theme, area, "Explore");
        for (i, (name, detail)) in [
            ("help", "All commands"),
            ("skills", "Skills"),
            ("endpoint", "Providers"),
            ("harness", "Harness"),
        ]
        .into_iter()
        .enumerate()
        {
            shortcut(
                frame,
                app,
                row(area, area.y + 2 + (i as u16) * step),
                &format!("/{name}"),
                detail,
                Action::Open(name),
            );
        }
    } else {
        section(frame, app.theme, area, "Attach a file");
        for (i, file) in files.into_iter().enumerate() {
            let name = path_label(&file, area.width.saturating_sub(4) as usize);
            shortcut(
                frame,
                app,
                row(area, area.y + 2 + (i as u16) * step),
                &format!("@{name}"),
                "",
                Action::Draft(format!("@{file} ")),
            );
        }
    }
}

fn guide(frame: &mut Frame, app: &App, area: Rect) {
    let height = area.height.min(5);
    let y = area.y + (area.height - height) / 2;
    frame.render_widget(
        Paragraph::new(tips(app, area.width as usize, height as usize)),
        Rect::new(area.x, y, area.width, height),
    );
}

// The plain terminal theme keeps a useful key reference in the row space
// occupied by the illustrated themes. It also works without colour.
fn key_reference(frame: &mut Frame, app: &App, area: Rect) {
    let t = app.theme;
    let desktop = app.desktop_only().is_some();
    let keys = [
        ("Shift+Enter", "Add a line to your prompt"),
        if desktop {
            ("/cua", "Check desktop access")
        } else {
            ("@path", "Include a project file")
        },
        ("Ctrl+F", "Search this conversation"),
        ("Alt+↑↓", "Move between prompts"),
        if desktop {
            ("/cua off", "Disconnect the desktop")
        } else {
            ("Ctrl+R", "Review workspace changes")
        },
        ("Ctrl+B", "Show or hide side panels"),
    ];
    let width = area.width.min(50);
    let x = area.x + (area.width - width) / 2;
    let step = if area.height >= 15 { 2 } else { 1 };
    let y = area.y + (area.height - (3 + 5 * step)) / 2;
    section(frame, t, Rect::new(x, y, width, 1), "Keyboard shortcuts");
    for (i, (key, detail)) in keys.iter().enumerate() {
        let line = Line::from(vec![
            Span::styled(format!("{key:<15}"), Style::default().fg(t.heading)),
            Span::styled(*detail, Style::default().fg(t.text)),
        ]);
        frame.render_widget(line, Rect::new(x, y + 2 + step * i as u16, width, 1));
    }
}

/// The prompt occupies exactly the same cells as in chat. Illustration and
/// shortcuts give way to larger drafts, completions, and very short terminals.
pub(super) fn draw(
    frame: &mut Frame,
    app: &mut App,
    area: Rect,
    columns: super::view::Columns,
    ms: u128,
) -> Rect {
    let t = app.theme;
    let main = columns.main;
    let (lines, cursor) = app.editor.layout(main.width as usize - 6);
    let max_rows = super::view::MAX_INPUT_ROWS.min((main.height / 3).max(1) as usize);
    let input_height = lines.len().clamp(1, max_rows) as u16 + 2;
    let input = Rect::new(
        main.x,
        main.bottom() - input_height - 1,
        main.width,
        input_height,
    );
    let top = if area.height >= 12 { 2 } else { 0 };
    let room = input.y - area.y - top;
    let single = columns.right.is_some() && columns.left.is_none();
    let hero = if single { main } else { area };
    let available = app.completion.is_none() && !app.editor.entering_key();
    let tour = app.guide.is_some();
    let deck = app.sidebar
        && room >= 14
        && (columns.right.is_some() || (area.width >= 86 && area.height >= 32));
    let step = if room >= 28 { 2 } else { 1 };
    let help = if tour && room >= 11 {
        5
    } else if tour && room >= 8 {
        3
    } else {
        1
    };
    let reserve = if deck {
        7 + 3 * step
    } else {
        help + u16::from(room >= 8)
    };
    let art_height = if t.illustrated() && hero.width >= 28 && room >= reserve + 5 {
        (room - reserve).min((hero.width / 4).max(5))
    } else {
        0
    };

    if top > 0 {
        header(frame, app, row(hero, hero.y));
    }
    let gap = room.saturating_sub(reserve + art_height);
    if art_height > 0 {
        dusk::draw(
            frame,
            Rect::new(hero.x, hero.y + top + gap / 3, hero.width, art_height),
            ms,
            t,
        );
    }
    if !t.illustrated() && gap >= 14 && main.width >= 46 && available {
        key_reference(
            frame,
            app,
            Rect::new(main.x, main.y + top, main.width, gap - gap / 3),
        );
    }
    if !available || (!deck && !single) || tour {
        app.home_focus = None;
    }
    if available || columns.right.is_some() {
        // Medium windows spend one side on actions and files. Full-width windows
        // put those groups on opposite sides, leaving suggestions above the editor.
        if let Some(right) = columns.right
            && single
        {
            let side_step = if right.height >= 26 { 2 } else { 1 };
            let files_y = right.y + 6 + 3 * side_step;
            quick_actions(frame, app, row(right, right.y), side_step);
            attachments(frame, app, row(right, files_y), side_step);
            frame.render_widget(
                Line::styled("ctrl+b hide panels", Style::default().fg(t.dim)),
                row(right, right.bottom() - 1),
            );
            for y in right.y..right.bottom() {
                frame.render_widget(
                    Span::styled("│", Style::default().fg(t.border)),
                    Rect::new(right.x - 2, y, 1, 1),
                );
            }
        }
        if deck {
            let y = input.y - reserve - gap / 3;
            let middle = Rect::new(main.x + 1, y, main.width - 2, 3 + 3 * step);
            if let (Some(left), Some(right)) = (columns.left, columns.right) {
                quick_actions(frame, app, row(left, y), step);
                if available && !tour {
                    examples(frame, app, row(middle, y), step);
                }
                attachments(frame, app, row(right, y), step);
            } else if single {
                if available && !tour {
                    examples(frame, app, row(middle, y), step);
                }
            } else if !tour {
                let half = (middle.width - 6) / 2;
                let left = Rect::new(middle.x, y, half, 1);
                let right = Rect::new(middle.x + half + 6, y, middle.width - half - 6, 1);
                quick_actions(frame, app, left, step);
                if app.files.is_empty() {
                    examples(frame, app, right, step);
                } else {
                    attachments(frame, app, right, step);
                }
            }
            if tour {
                guide(frame, app, middle);
            }
        } else if tour {
            guide(
                frame,
                app,
                Rect::new(main.x, input.y - reserve, main.width, help),
            );
        }
        if available && !tour && room >= 1 {
            let hint = if app.home_focus.is_some() {
                "↑ ↓ ← → move   ↵ select   esc return"
            } else {
                "tab select"
            };
            let line = shortcuts(app, main.width.saturating_sub(2) as usize);
            let line = if app.home_rows.is_empty() {
                line.centered()
            } else {
                line_with_end(
                    line.spans,
                    vec![Span::styled(hint, Style::default().fg(t.dim))],
                    main.width as usize - 2,
                )
            };
            frame.render_widget(
                line,
                Rect::new(
                    main.x + 1,
                    input.y - 1 - u16::from(room >= 8),
                    main.width - 2,
                    1,
                ),
            );
        }
    }
    draw_input(frame, app, input, &lines, cursor);
    draw_status(frame, app, row(main, main.bottom() - 1));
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
    let desktop = app
        .desktop_only()
        .map(|target| format!("Cua / {}", target.name()));
    let name = if let Some(name) = desktop.as_deref() {
        name
    } else if unicode_width::UnicodeWidthStr::width(path) > room {
        app.root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path)
    } else {
        path
    };
    let mut start = vec![
        Span::styled(
            "◈ arh",
            Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
        ),
        Span::styled("   ", Style::default()),
        Span::styled(clip_width(name, room), Style::default().fg(t.text)),
    ];
    if desktop.is_none()
        && let Some(branch) = &app.git_branch
    {
        let available = room.saturating_sub(unicode_width::UnicodeWidthStr::width(name));
        if available >= 9 {
            start.push(Span::styled(
                format!("  ·  {}", clip_width(branch, (available - 5).min(36))),
                Style::default().fg(t.dim),
            ));
        }
    }
    line_with_end(start, tag, width)
}
