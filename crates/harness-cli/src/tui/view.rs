//! Layout for the interactive terminal. All coordinates used for mouse input come
//! from the same rectangles used to paint the last frame.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block as Frame_, BorderType, Borders, Paragraph};
use unicode_width::UnicodeWidthStr;

use super::app::App;
use super::transcript::{clip_width, tool_title};
use super::{home, menu};
use harness_tui::glyphs;

pub const MAX_INPUT_ROWS: usize = 10;

pub fn row(area: Rect, y: u16) -> Rect {
    Rect::new(area.x, y, area.width, 1)
}

pub fn centered(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width);
    let height = height.min(area.height);
    Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    )
}

/// Keep the second group flush right, dropping the whole group if it won't fit.
pub fn line_with_end(
    mut start: Vec<Span<'static>>,
    end: Vec<Span<'static>>,
    width: usize,
) -> Line<'static> {
    let used: usize = start.iter().chain(&end).map(Span::width).sum();
    if used < width && !end.is_empty() {
        start.push(Span::raw(" ".repeat(width - used)));
        start.extend(end);
    }
    Line::from(start)
}

/// The transcript, welcome page, picker anchor and editor share these column edges.
/// Keep at least 84 columns for the composer when opening either side.
#[derive(Clone, Copy)]
pub(super) struct Columns {
    pub main: Rect,
    pub left: Option<Rect>,
    pub right: Option<Rect>,
}

impl Columns {
    pub fn new(area: Rect, enabled: bool) -> Self {
        let mut main = area;
        let mut left = None;
        let mut right = None;
        if enabled && area.width >= 116 && area.height >= 20 {
            let both = area.width >= 146 && area.height >= 24;
            let width = if both {
                ((u32::from(area.width) * 18 / 100) as u16).clamp(26, 54)
            } else {
                (area.width / 4).clamp(28, 40).min(area.width - 88)
            };
            right = Some(Rect::new(area.right() - width, area.y, width, area.height));
            main.width -= width + 4;
            if both {
                left = Some(Rect::new(area.x, area.y, width, area.height));
                main.x += width + 4;
                main.width -= width + 4;
            }
        }
        Self { main, left, right }
    }
}

pub fn draw(frame: &mut Frame, app: &mut App, now_ms: u128) {
    let screen = frame.area();
    let preview = app.theme_preview().filter(|_| app.approvals.is_empty());
    let scene_ms = app.scene_time(now_ms);
    let t = preview.unwrap_or(app.theme);
    app.menu_rows.clear();
    app.home_rows.clear();
    app.view_rect = Rect::default();
    app.side_rows.clear();
    app.latest_rect = Rect::default();
    app.shown_approval = None;
    frame
        .buffer_mut()
        .set_style(screen, Style::default().fg(t.text).bg(t.canvas));
    if screen.width < 20 || screen.height < 8 {
        frame.render_widget(Paragraph::new("Resize to 20 × 8"), screen);
        return;
    }
    let margin = match screen.width {
        0..=39 => 0,
        40..=77 => 1,
        _ => 2,
    };
    let width = screen.width - margin * 2;
    let home = app.home();
    let area = centered(screen, width, screen.height);
    let spinner = if app.animations {
        glyphs::spin_frame(now_ms)
    } else {
        "●"
    };

    // The same thing owns the display and the keyboard. An approval that interrupts
    // a picker must be visible before a key can answer it.
    if app.approvals.is_empty()
        && let Some(review) = &mut app.review
    {
        review.draw(frame, area, t);
        return;
    }
    if let Some(theme) = preview {
        menu::themes(frame, app, area, theme, scene_ms);
        return;
    }
    let columns = Columns::new(area, app.sidebar);
    let input = if home {
        home::draw(frame, app, area, columns, scene_ms)
    } else {
        let input = chat(frame, app, columns.main, spinner, now_ms);
        super::sidebar::draw(frame, app, columns);
        input
    };
    if app.approvals.is_empty() && app.picker.is_some() {
        menu::picker(frame, app, screen, spinner);
    } else if app.approvals.is_empty() && app.completion.is_some() {
        menu::completion(frame, app, input);
    }
}

pub fn header(frame: &mut Frame, app: &App, area: Rect) {
    let home = std::env::var_os("HOME");
    let path = home
        .as_ref()
        .and_then(|dir| app.root.strip_prefix(dir).ok())
        .map(|path| std::path::Path::new("~").join(path))
        .unwrap_or_else(|| app.root.clone());
    let area = Rect::new(area.x + 1, area.y, area.width - 2, 1);
    frame.render_widget(
        home::identity(app, area.width as usize, &path.to_string_lossy()),
        area,
    );
}

fn chat(frame: &mut Frame, app: &mut App, area: Rect, spinner: &'static str, now_ms: u128) -> Rect {
    let t = app.theme;
    let h = area.height;
    let top = if h >= 20 {
        3
    } else if h >= 12 {
        1
    } else {
        0
    };
    if top > 0 {
        header(frame, app, row(area, area.y));
    }
    if top == 3 {
        let width = area.width as usize - 2;
        let rule = if t.illustrated() {
            super::dusk::horizon(width, (app.running && app.animations).then_some(now_ms), t)
        } else {
            Line::styled("─".repeat(width), Style::default().fg(t.border))
        };
        frame.render_widget(rule, Rect::new(area.x + 1, area.y + 1, area.width - 2, 1));
    }

    let status = row(area, area.bottom() - 1);
    let mut input = Rect::default();
    let bottom = if !app.approvals.is_empty() {
        approval(
            frame,
            app,
            Rect::new(area.x, area.y + top, area.width, h - top - 1),
        )
    } else if app.find.is_some() {
        input = Rect::new(area.x, status.y - 3, area.width, 3);
        input.y
    } else {
        let (lines, cursor) = app.editor.layout(area.width as usize - 6);
        let max_rows = MAX_INPUT_ROWS.min((h / 3).max(1) as usize);
        let rows = lines.len().clamp(1, max_rows) as u16;
        input = Rect::new(area.x, status.y - rows - 2, area.width, rows + 2);
        let room = (input.y - area.y - top).saturating_sub(1);
        let activity = activity_height(app).min(room);
        let live = Rect::new(area.x, input.y - activity, area.width, activity);
        draw_activity(frame, app, live, spinner, now_ms);
        draw_input(frame, app, input, &lines, cursor);
        live.y
    };
    let body = Rect::new(
        area.x + 1,
        area.y + top,
        area.width - 2,
        bottom - area.y - top,
    );
    let (lines, _) = app.transcript_window(body.width as usize, body.height as usize, spinner);
    frame.render_widget(Paragraph::new(lines), body);
    app.view_rect = body;
    if app.find.is_some() && app.approvals.is_empty() {
        super::find::draw(frame, app, input);
    }
    paint_selection(frame, app, body);
    draw_status(frame, app, status);
    input
}

/// Reverse-video the selected cells that are on screen.
fn paint_selection(frame: &mut Frame, app: &App, body: Rect) {
    let Some(selection) = app.selection else {
        return;
    };
    let ((r0, c0), (r1, c1)) = selection.ordered();
    let buffer = frame.buffer_mut();
    for y in body.y..body.bottom() {
        let screen_row = (y - body.y) as usize;
        let row = screen_row + app.view_start;
        if row < r0 || row > r1 {
            continue;
        }
        let from = if row == r0 { c0 } else { 0 };
        let to = if row == r1 {
            c1
        } else {
            body.width as usize - 1
        };
        for x in from..=to.min(body.width as usize - 1) {
            let cell = &mut buffer[(body.x + x as u16, y)];
            cell.set_style(cell.style().add_modifier(Modifier::REVERSED));
        }
    }
}

/// Let the operator inspect the whole request, including multiline commands and edit
/// bodies. The decision keys stay pinned while the body scrolls.
fn approval(frame: &mut Frame, app: &mut App, area: Rect) -> u16 {
    let Some((call, _, origin)) = app.approvals.front() else {
        return area.bottom();
    };
    let t = app.theme;
    let (name, _) = tool_title(&call.name, &call.arguments);
    let label = origin
        .as_ref()
        .map_or(name.clone(), |agent| format!("{agent} · {name}"));
    let w = area.width as usize - 4;
    let desktop = app.agent.cua.as_ref().filter(|_| {
        origin.is_none() && matches!(call.name.as_str(), "computer_screenshot" | "computer")
    });
    let detail = if let Some(target) = desktop {
        let action = if call.name == "computer" {
            format!(
                "Send input to {} ({}) and share the resulting screen",
                target.name(),
                crate::cua::input_summary(&call.arguments)
            )
        } else {
            match crate::cua::screenshot_delay(&call.arguments) {
                Ok(0) => format!("Share the screen of {}", target.name()),
                Ok(ms) => format!("Wait {ms} ms, then share the screen of {}", target.name()),
                Err(_) => format!("Invalid screenshot request for {}", target.name()),
            }
        };
        let mut body = format!("{action} with {}/{}.", app.spec.endpoint, app.spec.model);
        if call.name == "computer" || crate::cua::screenshot_delay(&call.arguments).is_err() {
            body.push('\n');
            body.push_str(&serde_json::to_string_pretty(&call.arguments).unwrap_or_default());
        }
        Some(body)
    } else if matches!(call.name.as_str(), "shell" | "bash")
        && call.arguments.as_object().is_some_and(|o| o.len() == 1)
    {
        call.arguments["command"].as_str().map(String::from)
    } else {
        None
    }
    .unwrap_or_else(|| serde_json::to_string_pretty(&call.arguments).unwrap_or_default());
    let lines: Vec<_> = detail
        .lines()
        .flat_map(|line| super::markdown::hard_wrap(line, w))
        .collect();
    let visible = lines
        .len()
        .max(1)
        .min((area.height as usize).saturating_sub(5).clamp(1, 10));
    let height = visible as u16 + 4;
    let rect = Rect::new(area.x, area.bottom() - height, area.width, height);
    let title = format!(" allow {}? ", clip_width(&label, w.saturating_sub(9)));
    let style = Style::default().fg(t.warn).add_modifier(Modifier::BOLD);
    let mut card = Frame_::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .style(Style::default().bg(t.surface))
        .border_style(Style::default().fg(t.warn))
        .title(Span::styled(title, style));
    if app.approvals.len() > 1 && w > 45 {
        card = card.title_top(
            Line::styled(format!(" {} pending ", app.approvals.len()), style).right_aligned(),
        );
    }
    frame.render_widget(card, rect);
    let content = Rect::new(rect.x + 2, rect.y + 1, rect.width - 4, visible as u16);
    app.approval_scroll = app.approval_scroll.min(lines.len().saturating_sub(visible));
    let first = app.approval_scroll;
    let body = lines
        .iter()
        .skip(first)
        .take(visible)
        .map(|line| Line::raw(line.as_str()))
        .collect::<Vec<_>>();
    frame.render_widget(
        Paragraph::new(body).style(Style::default().fg(t.code)),
        content,
    );
    let scope = super::worker::approval_scope(call);
    let message = if visible < lines.len() {
        format!("↑↓ {}/{}", first + visible, lines.len())
    } else {
        String::new()
    };
    let always = if desktop.is_some() {
        let access = if call.name == "computer" {
            "all input and follow-up screens"
        } else {
            "screenshots"
        };
        format!("Always allows {access} until disconnect")
    } else {
        format!("Always allows {scope} for this session")
    };
    frame.render_widget(
        line_with_end(
            vec![Span::styled(
                clip_width(&always, w.saturating_sub(message.width() + 1)),
                Style::default().fg(t.dim),
            )],
            vec![Span::styled(message, style)],
            w,
        ),
        row(content, content.bottom()),
    );
    let keys = if w >= 35 {
        "y yes, once     n deny     a always"
    } else if w >= 23 {
        "y yes   n no   a always"
    } else {
        "y yes n no a all"
    };
    frame.render_widget(
        Line::styled(
            keys,
            Style::default().fg(t.text).add_modifier(Modifier::BOLD),
        ),
        row(content, content.bottom() + 1),
    );
    app.shown_approval = Some((call.id.clone(), origin.clone()));
    rect.y
}

fn activity_height(app: &App) -> u16 {
    let mut rows = u16::from(app.improve.is_some());
    rows += app
        .swarms
        .iter()
        .filter(|j| j.finished.is_none())
        .count()
        .min(3) as u16;
    if app.running {
        rows += 1 + app.pending_calls.len().min(3) as u16;
    }
    rows += app
        .queue
        .iter()
        .filter(|(d, _)| !d.is_empty())
        .take(3)
        .count() as u16;
    rows
}

fn draw_activity(frame: &mut Frame, app: &App, area: Rect, spinner: &str, now_ms: u128) {
    let t = app.theme;
    if area.height == 0 {
        return;
    }
    let mut lines = Vec::new();
    // One quiet line per background swarm; its agents' chatter never reaches the chat.
    for job in app.swarms.iter().filter(|j| j.finished.is_none()).take(3) {
        let secs = job.started.elapsed().as_secs();
        let working = job
            .status
            .agents
            .iter()
            .filter(|(_, state)| state == "working")
            .count();
        let mut detail = format!("{}m{:02}s · {}", secs / 60, secs % 60, job.status.phase);
        if working > 0 {
            detail.push_str(&format!(" · {working} working"));
        }
        if job.status.tokens > 0 {
            detail.push_str(&format!(" · {} tok", glyphs::tokens(job.status.tokens)));
        }
        let room = (area.width as usize).saturating_sub(detail.width() + 16);
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(format!("{spinner} "), Style::default().fg(t.tool)),
            Span::styled(
                "Swarm ",
                Style::default().fg(t.tool).add_modifier(Modifier::BOLD),
            ),
            Span::styled(clip_width(&job.goal, room.max(8)), Style::default()),
            Span::styled(format!(" ({detail})"), Style::default().fg(t.dim)),
        ]));
    }
    if let Some(job) = &app.improve {
        let elapsed = job.started.elapsed().as_secs();
        let width = area.width as usize;
        let label = if job.compare { "Compare" } else { "Search" };
        let clock = format!("{}m{:02}s", elapsed / 60, elapsed % 60);
        let time = if width >= 42 {
            format!(" · {clock}")
        } else {
            String::new()
        };
        let status = clip_width(
            &job.status,
            width.saturating_sub(6 + label.len() + time.chars().count()),
        );
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(format!("{spinner} "), Style::default().fg(t.accent)),
            Span::styled(
                label,
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!("{time} · {status}"), Style::default().fg(t.dim)),
        ]));
    }
    if app.running {
        let elapsed = app
            .run_started
            .map(|at| at.elapsed().as_secs())
            .unwrap_or_default();
        let tokens = app.streamed_chars / 4;
        let mut detail = format!("{elapsed}s");
        if tokens > 0 {
            detail.push_str(&format!(" · ↓ {} tokens", glyphs::tokens(tokens as u64)));
        }
        detail.push_str(" · esc to interrupt");
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(format!("{spinner} "), Style::default().fg(t.warn)),
            Span::styled(
                format!("{}…", app.activity),
                Style::default().fg(t.warn).add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" ({detail})"), Style::default().fg(t.dim)),
        ]));
        // Tool calls the model is still writing, before they can run.
        for (name, bytes) in app.pending_calls.values().take(3) {
            let label = if name.is_empty() {
                "a tool call".to_string()
            } else {
                tool_title(name, &serde_json::Value::Null).0
            };
            let text = format!("Writing {label}… {}", byte_size(*bytes));
            let mut spans = vec![Span::styled("   ⎿ ", Style::default().fg(t.dim))];
            if app.animations {
                spans.extend(sweep(&text, now_ms, t));
            } else {
                spans.push(Span::styled(text, Style::default().fg(t.dim)));
            }
            lines.push(Line::from(spans));
        }
    }
    for (display, _) in app.queue.iter().filter(|(d, _)| !d.is_empty()).take(3) {
        lines.push(Line::from(Span::styled(
            format!(
                "   queued: {}",
                clip_width(display, area.width as usize - 12)
            ),
            Style::default().fg(t.dim),
        )));
    }
    frame.render_widget(Paragraph::new(lines), area);
}

fn byte_size(bytes: usize) -> String {
    if bytes >= 1024 {
        format!("{:.1}k chars", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} chars")
    }
}

/// A dim line with a bright band travelling across it.
fn sweep(text: &str, ms: u128, t: super::theme::Theme) -> Vec<Span<'static>> {
    let chars: Vec<char> = text.chars().collect();
    let head = (ms / 35) as i64 % (chars.len() as i64 + 12) - 6;
    chars
        .iter()
        .enumerate()
        .map(|(index, ch)| {
            let style = match (index as i64 - head).abs() {
                0 => Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
                1..=3 => Style::default().fg(t.accent),
                _ => Style::default().fg(t.dim),
            };
            Span::styled(ch.to_string(), style)
        })
        .collect()
}

pub fn draw_input(
    frame: &mut Frame,
    app: &App,
    area: Rect,
    lines: &[String],
    cursor: (usize, usize),
) {
    let t = app.theme;
    let width = area.width as usize - 6;
    let rows = area.height as usize - 2;
    let first = cursor.0.saturating_sub(rows - 1);
    let mut block = Frame_::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .style(Style::default().bg(t.surface))
        .border_style(
            Style::default().fg(if app.editor.is_empty() && t.illustrated() {
                t.border
            } else {
                t.focus
            }),
        );
    if lines.len() > rows {
        block = block.title_top(
            Line::styled(
                format!(" {}/{} ", cursor.0 + 1, lines.len()),
                Style::default().fg(t.dim),
            )
            .right_aligned(),
        );
    }
    frame.render_widget(block, area);
    let inner = Rect::new(area.x + 2, area.y + 1, area.width - 4, rows as u16);
    let secret = app.editor.entering_key();
    let prompt = Span::styled(
        "› ",
        Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
    );
    if app.editor.is_empty() {
        let placeholder = match (app.running, width) {
            (true, 38..) => "Steer the agent at its next step",
            (true, _) => "Send guidance",
            (false, 35..)
                if app
                    .desktop_only()
                    .is_some_and(|d| d.view_only(app.agent.read_only)) =>
            {
                "Ask about the sandbox screen"
            }
            (false, 35..) if app.desktop_only().is_some() => "Describe a task for this desktop",
            (false, _) if app.desktop_only().is_some() => "Ask about the screen",
            (false, 52..) if !app.home() => "Ask anything, @ attach a file or / for commands",
            (false, 36..) => "Ask anything about this project",
            _ => "Ask anything",
        };
        let send = if width >= 46 && app.guide.is_none() {
            vec![Span::styled("↵ send", Style::default().fg(t.dim))]
        } else {
            Vec::new()
        };
        frame.render_widget(
            line_with_end(
                vec![
                    prompt,
                    Span::styled(clip_width(placeholder, width), Style::default().fg(t.dim)),
                ],
                send,
                inner.width as usize,
            ),
            inner,
        );
    } else {
        let shown: Vec<_> = lines
            .iter()
            .enumerate()
            .skip(first)
            .take(rows)
            .map(|(i, line)| {
                let lead = if i == 0 {
                    prompt.clone()
                } else {
                    Span::raw("  ")
                };
                let text = if secret {
                    if i == 0 {
                        format!("/key {}", "•".repeat(line.width().saturating_sub(5)))
                    } else {
                        "•".repeat(line.width())
                    }
                } else {
                    line.clone()
                };
                Line::from(vec![lead, Span::raw(text)])
            })
            .collect();
        frame.render_widget(Paragraph::new(shown), inner);
    }
    frame.set_cursor_position((
        inner.x + 2 + cursor.1.min(width) as u16,
        inner.y + (cursor.0 - first) as u16,
    ));
}

/// Keep both permissions intact at every width, even with a long sandbox name.
fn access_status(app: &App, width: usize) -> String {
    let mode = app.mode().label();
    let approval = format!("approve: {mode}");
    let Some(target) = &app.agent.cua else {
        return if width < 31 { mode.into() } else { approval };
    };

    let read_only = app.agent.read_only;
    let access = if target.view_only(read_only) {
        "view"
    } else if target.desktop_only(read_only) {
        "control"
    } else {
        "control+tools"
    };
    // Reserve enough space for a typical model name. Shorten the permission
    // wording before shortening the desktop identity, which may distinguish
    // two running sandboxes.
    let budget = width.saturating_sub(app.spec.model.width().clamp(6, 12) + 3);
    let full = format!("cua {} · {approval}", target.label(read_only));
    if full.width() <= budget && target.name().width() <= 24 {
        return full;
    }
    for permission in [approval.as_str(), mode] {
        let suffix = format!(" · {access} · {permission}");
        let room = budget.saturating_sub(4 + suffix.width()).min(24);
        if room >= target.name().width().min(8) {
            return format!("cua {}{suffix}", clip_width(target.name(), room));
        }
    }
    let brief = format!("cua {access} · {mode}");
    if brief.width() < width {
        brief
    } else if target.desktop_only(read_only) {
        format!("cua {access} {mode}")
    } else {
        format!("cua+tools {mode}")
    }
}

pub fn draw_status(frame: &mut Frame, app: &mut App, area: Rect) {
    let t = app.theme;
    let dim = Style::default().fg(t.dim);
    let area = Rect::new(area.x + 1, area.y, area.width - 2, 1);
    let width = area.width as usize;
    let approval = access_status(app, width);
    let approval_style = match app.mode() {
        crate::agent_cli::ApprovalMode::Auto => dim.fg(t.warn),
        _ => dim,
    };
    let available = width.saturating_sub(approval.width() + 3);
    let left = if let Some((hint, _)) = &app.hint {
        vec![Span::styled(
            clip_width(hint, available),
            Style::default().fg(t.warn),
        )]
    } else if app.scroll > 0 && !app.home() && app.find.is_none() && app.approvals.is_empty() {
        let button = clip_width(" ↓ Latest ", available);
        let mut used = button.width();
        app.latest_rect = Rect::new(area.x, area.y, used as u16, 1);
        let mut spans = vec![Span::styled(
            button,
            Style::default()
                .bg(t.selected)
                .fg(t.accent)
                .add_modifier(Modifier::BOLD),
        )];
        let key = if app.running { "ctrl+end" } else { "esc" };
        for text in [format!("  {} below", app.scroll), format!(" · {key}")] {
            used += text.width();
            if used > available {
                break;
            }
            spans.push(Span::styled(text, dim));
        }
        spans
    } else {
        let mut spans = vec![Span::styled(
            clip_width(&app.spec.model, available.min(width / 2)),
            Style::default().fg(t.heading),
        )];
        let used = spans[0].width();
        if app.desktop_only().is_none()
            && !app.harness_name.is_empty()
            && app.harness_name != "…"
            && used + app.harness_name.width() + 3 <= available
        {
            spans.push(Span::styled(format!(" · {}", app.harness_name), dim));
        }
        spans
    };
    let used: usize = left.iter().map(Span::width).sum();
    let mut right = vec![Span::styled(approval, approval_style)];
    let mut room = width.saturating_sub(used + right[0].width() + 2);
    let mut add = |span: Span<'static>| {
        if span.width() + 3 <= room {
            room -= span.width() + 3;
            right.insert(0, Span::styled(" · ", dim));
            right.insert(0, span);
        }
    };
    if let Some((used, limit)) = app.context
        && limit > 0
    {
        let percent = used as f64 * 100.0 / limit as f64;
        let style = if percent >= 85.0 {
            dim.fg(t.err)
        } else if percent >= 65.0 {
            dim.fg(t.warn)
        } else {
            dim
        };
        add(Span::styled(format!("{percent:.0}% ctx"), style));
    }
    let tokens = app.usage.total();
    if tokens > 0 {
        if app.profile.pricing.is_some() && !app.incomplete_usage {
            add(Span::styled(app.cost_text(), dim));
        }
        let suffix = if app.incomplete_usage { "+" } else { "" };
        add(Span::styled(
            format!("{}{suffix} tok", glyphs::tokens(tokens)),
            dim,
        ));
    } else if app.incomplete_usage {
        add(Span::styled("partial usage", dim));
    }
    if app.expanded {
        add(Span::styled("expanded", dim.fg(t.accent)));
    }
    if app.tool_display != super::transcript::ToolDisplay::Full {
        add(Span::styled(
            format!("{} tools", app.tool_display.label()),
            dim.fg(t.tool),
        ));
    }
    frame.render_widget(line_with_end(left, right, width), area);
}
