//! Drawing: transcript, activity line, approval card, input box, status bar, and overlays.

use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block as Frame_, BorderType, Borders, Clear, Paragraph};
use unicode_width::UnicodeWidthStr;

use super::app::App;
use super::transcript::{clip_width, tool_title};
use harness_tui::glyphs;

const MAX_INPUT_ROWS: usize = 10;

pub fn draw(frame: &mut Frame, app: &mut App, now_ms: u128) {
    let area = frame.area();
    if area.width < 20 || area.height < 8 {
        frame.render_widget(Paragraph::new("terminal too small"), area);
        return;
    }
    let t = app.theme;
    let spinner = glyphs::spin_frame(now_ms);
    let inner_width = area.width.saturating_sub(4) as usize;
    let (input_lines, cursor) = app.editor.layout(inner_width.max(4));
    let input_rows = input_lines.len().clamp(1, MAX_INPUT_ROWS);
    let activity_rows = activity_height(app);

    let [transcript_area, activity_area, input_area, status_area] = Layout::vertical([
        Constraint::Min(1),
        Constraint::Length(activity_rows),
        Constraint::Length(input_rows as u16 + 2),
        Constraint::Length(1),
    ])
    .areas(area);

    // Transcript, with a one-column side margin.
    let body = Rect {
        x: transcript_area.x + 1,
        width: transcript_area.width.saturating_sub(2),
        ..transcript_area
    };
    let (lines, total) = app.transcript_window(body.width as usize, body.height as usize, spinner);
    let pad = (body.height as usize).saturating_sub(lines.len());
    let mut shown: Vec<Line> = vec![Line::default(); pad];
    shown.extend(lines);
    frame.render_widget(Paragraph::new(shown), body);
    app.view_rect = body;
    app.view_pad = pad;
    paint_selection(frame, app, body);
    if app.scroll > 0 {
        let note = format!(
            " ↓ {} more line(s) · pgdn / esc to jump back ",
            app.scroll.min(total)
        );
        let w = note.width() as u16;
        let rect = Rect {
            x: body.right().saturating_sub(w),
            y: body.bottom().saturating_sub(1),
            width: w.min(body.width),
            height: 1,
        };
        frame.render_widget(Clear, rect);
        frame.render_widget(
            Paragraph::new(Span::styled(
                note,
                Style::default()
                    .fg(t.accent)
                    .add_modifier(Modifier::REVERSED),
            )),
            rect,
        );
    }

    draw_activity(frame, app, activity_area, spinner, now_ms);
    draw_input(frame, app, input_area, &input_lines, cursor, input_rows);
    draw_status(frame, app, status_area);

    // Overlays sit just above the input box.
    if let Some(picker) = app.picker.clone() {
        // Pickers take over everything above the status bar: one calm, borderless panel.
        let panel = Rect {
            x: area.x,
            y: area.y,
            width: area.width,
            height: status_area.y.saturating_sub(area.y),
        };
        draw_picker(frame, app, &picker, panel, now_ms);
    } else if let Some(completion) = app.completion.clone()
        && app.approvals.is_empty()
    {
        // As many rows as fit above the input (up to 8), scrolled to keep the selection visible.
        let room = input_area
            .y
            .saturating_sub(transcript_area.y)
            .saturating_sub(2) as usize;
        let rows = completion.items.len().min(8).min(room.max(1));
        let first = completion
            .selected
            .saturating_sub(rows.saturating_sub(1))
            .min(completion.items.len().saturating_sub(rows));
        let above = first;
        let below = completion.items.len().saturating_sub(first + rows);
        let rows = rows as u16;
        let width = transcript_area.width.min(72);
        let rect = Rect {
            x: transcript_area.x + 1,
            y: input_area.y.saturating_sub(rows + 2),
            width,
            height: rows + 2,
        };
        frame.render_widget(Clear, rect);
        let mut block = Frame_::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(t.border));
        if above > 0 {
            block = block.title_top(
                Line::from(Span::styled(
                    format!(" ↑ {above} more "),
                    Style::default().fg(t.dim),
                ))
                .right_aligned(),
            );
        }
        if below > 0 {
            block = block.title_bottom(
                Line::from(Span::styled(
                    format!(" ↓ {below} more "),
                    Style::default().fg(t.dim),
                ))
                .right_aligned(),
            );
        }
        let inner = block.inner(rect);
        frame.render_widget(block, rect);
        let lines: Vec<Line> = completion
            .items
            .iter()
            .enumerate()
            .skip(first)
            .take(rows as usize)
            .map(|(index, item)| {
                let selected = index == completion.selected;
                let style = if selected {
                    Style::default().fg(t.accent).add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                };
                Line::from(vec![
                    Span::styled(if selected { "› " } else { "  " }, style),
                    Span::styled(clip_width(&item.label, inner.width as usize / 2 + 8), style),
                    Span::styled(format!("  {}", item.detail), Style::default().fg(t.dim)),
                ])
            })
            .collect();
        frame.render_widget(Paragraph::new(lines), inner);
    }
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
        if screen_row < app.view_pad {
            continue;
        }
        let row = screen_row - app.view_pad + app.view_start;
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

fn activity_height(app: &App) -> u16 {
    if let Some((call, _, _)) = app.approvals.front() {
        let (_, detail) = tool_title(&call.name, &call.arguments);
        let lines = detail.lines().count().clamp(1, 6) as u16;
        // detail + blank + key row, inside a two-row border.
        return lines + 4;
    }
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
    rows += app.queue.len().min(3) as u16;
    rows
}

fn draw_activity(frame: &mut Frame, app: &App, area: Rect, spinner: &str, now_ms: u128) {
    let t = app.theme;
    if area.height == 0 {
        return;
    }
    if let Some((call, _, origin)) = app.approvals.front() {
        let (label, detail) = tool_title(&call.name, &call.arguments);
        let label = match origin {
            Some(origin) => format!("{origin} · {label}"),
            None => label,
        };
        let key = super::worker::always_key(call);
        let always = key.strip_prefix("shell:").map_or_else(
            || format!("{} this session", call.name),
            |p| format!("`{p}` commands"),
        );
        let color = if glyphs::pulse_on(now_ms) {
            t.warn
        } else {
            t.accent
        };
        let block = Frame_::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(color))
            .title(Span::styled(
                format!(" ▸ allow {label}? "),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ));
        let rect = Rect {
            x: area.x + 1,
            width: area.width.saturating_sub(2),
            ..area
        };
        let inner = block.inner(rect);
        frame.render_widget(block, rect);
        let mut lines: Vec<Line> = detail
            .lines()
            .take(6)
            .map(|line| {
                Line::from(Span::styled(
                    clip_width(line, inner.width as usize),
                    Style::default().fg(t.code),
                ))
            })
            .collect();
        if lines.is_empty() {
            lines.push(Line::from(call.arguments.to_string()));
        }
        lines.push(Line::default());
        lines.push(Line::from(vec![
            Span::styled("y", Style::default().fg(t.ok).add_modifier(Modifier::BOLD)),
            Span::raw(" yes   "),
            Span::styled("a", Style::default().fg(t.ok).add_modifier(Modifier::BOLD)),
            Span::raw(format!(" yes, always allow {always}   ")),
            Span::styled("n", Style::default().fg(t.err).add_modifier(Modifier::BOLD)),
            Span::raw(" no (esc)"),
        ]));
        frame.render_widget(Paragraph::new(lines), inner);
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
        let status = clip_width(&job.status, (area.width as usize).saturating_sub(40));
        lines.push(Line::from(vec![
            Span::raw(" "),
            Span::styled(format!("{spinner} "), Style::default().fg(t.accent)),
            Span::styled(
                "Improving harness…",
                Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" ({}m{:02}s · {status})", elapsed / 60, elapsed % 60),
                Style::default().fg(t.dim),
            ),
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

fn draw_input(
    frame: &mut Frame,
    app: &App,
    area: Rect,
    lines: &[String],
    cursor: (usize, usize),
    rows: usize,
) {
    let t = app.theme;
    let focused = app.approvals.is_empty() && app.picker.is_none();
    let block = Frame_::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(if focused { t.border } else { t.dim }));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let prompt = Span::styled(
        "› ",
        Style::default().fg(t.accent).add_modifier(Modifier::BOLD),
    );
    if app.editor.is_empty() {
        let placeholder = if app.running {
            "Type to queue a message for when the agent finishes"
        } else {
            "Ask anything · / for commands · @ to attach a file"
        };
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                prompt,
                Span::styled(placeholder, Style::default().fg(t.dim)),
            ])),
            inner,
        );
        if focused {
            frame.set_cursor_position((inner.x + 2, inner.y));
        }
        return;
    }
    // Keep the cursor row visible when the text is taller than the box.
    let first = cursor.0.saturating_sub(rows.saturating_sub(1));
    let shown: Vec<Line> = lines
        .iter()
        .enumerate()
        .skip(first)
        .take(rows)
        .map(|(index, line)| {
            let lead = if index == 0 {
                prompt.clone()
            } else {
                Span::raw("  ")
            };
            Line::from(vec![lead, Span::raw(line.clone())])
        })
        .collect();
    frame.render_widget(Paragraph::new(shown), inner);
    if focused {
        frame.set_cursor_position((
            inner.x + 2 + cursor.1 as u16,
            inner.y + (cursor.0 - first) as u16,
        ));
    }
}

fn draw_status(frame: &mut Frame, app: &App, area: Rect) {
    let t = app.theme;
    let dim = Style::default().fg(t.dim);
    let left = if let Some((hint, _)) = &app.hint {
        vec![Span::styled(
            format!(" {hint}"),
            Style::default().fg(t.warn).add_modifier(Modifier::BOLD),
        )]
    } else {
        vec![
            Span::styled(" ◈ ", Style::default().fg(t.accent)),
            Span::styled(
                app.spec.model.clone(),
                Style::default().add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" · {}", app.spec.endpoint), dim),
        ]
    };
    // Right-hand items, most important first. When the bar is too narrow, items drop from
    // the end of this list rather than the whole side disappearing.
    let mut items: Vec<Span<'static>> = Vec::new();
    items.push(Span::styled(
        format!("approve: {}", app.mode().label()),
        Style::default().fg(match app.mode() {
            crate::agent_cli::ApprovalMode::Auto => t.warn,
            _ => t.dim,
        }),
    ));
    if let Some((tokens, limit)) = app.context
        && limit > 0
    {
        let percent = tokens as f64 * 100.0 / limit as f64;
        let color = if percent >= 80.0 {
            t.err
        } else if percent >= 50.0 {
            t.warn
        } else {
            t.dim
        };
        let text = if percent < 10.0 {
            format!("ctx {percent:.1}%")
        } else {
            format!("ctx {percent:.0}%")
        };
        items.push(Span::styled(text, Style::default().fg(color)));
    }
    let total = app.usage.input_tokens + app.usage.output_tokens + app.usage.cache_read_tokens;
    items.push(Span::styled(format!("{} tok", glyphs::tokens(total)), dim));
    if app.profile.pricing.is_some() {
        items.push(Span::styled(app.cost_text(), dim));
    }
    items.push(Span::styled(app.harness_name.clone(), dim));
    if app.tool_display != super::transcript::ToolDisplay::Full {
        items.push(Span::styled(
            format!("tools: {}", app.tool_display.label()),
            Style::default().fg(t.accent),
        ));
    }
    if app.expanded {
        items.push(Span::styled("expanded", Style::default().fg(t.accent)));
    }
    let left_w: usize = left.iter().map(|s| s.content.width()).sum();
    let room = (area.width as usize).saturating_sub(left_w + 2);
    let width_of = |items: &[Span]| -> usize {
        items.iter().map(|s| s.content.width()).sum::<usize>()
            + items.len().saturating_sub(1) * 3
            + 1
    };
    while items.len() > 1 && width_of(&items) > room {
        items.pop();
    }
    // Display order: least important on the left, approvals at the far right.
    items.reverse();
    let mut right: Vec<Span<'static>> = Vec::new();
    for (index, item) in items.into_iter().enumerate() {
        if index > 0 {
            right.push(Span::styled(" · ", dim));
        }
        right.push(item);
    }
    right.push(Span::raw(" "));
    let right_w: usize = right.iter().map(|s| s.content.width()).sum();
    let gap = (area.width as usize).saturating_sub(left_w + right_w);
    let mut spans = left;
    if left_w + right_w <= area.width as usize {
        spans.push(Span::raw(" ".repeat(gap)));
        spans.extend(right);
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn draw_picker(
    frame: &mut Frame,
    app: &App,
    picker: &super::app::Picker,
    area: Rect,
    now_ms: u128,
) {
    use super::app::PickerKind;
    let t = app.theme;
    frame.render_widget(Clear, area);
    let w = area.width.saturating_sub(4) as usize;
    let x = area.x + 2;
    let dim = Style::default().fg(t.dim);
    let rule = || Line::from(Span::styled("─".repeat(w), Style::default().fg(t.border)));
    let command = match picker.kind {
        PickerKind::Model => "/model",
        PickerKind::Endpoint => "/endpoint",
        PickerKind::Resume => "/resume",
        PickerKind::Settings => "/settings",
        PickerKind::Harness => "/harness",
    };
    let home = std::env::var("HOME").unwrap_or_default();
    let cwd = app.root.display().to_string();
    let cwd = if !home.is_empty() && cwd.starts_with(&home) {
        format!("~{}", &cwd[home.len()..])
    } else {
        cwd
    };

    let mut lines: Vec<Line> = vec![
        Line::default(),
        // The command that opened this panel, echoed like a submitted prompt.
        Line::from(vec![
            Span::styled(" ❯ ", Style::default().fg(t.accent).bg(t.border)),
            Span::styled(
                format!(
                    "{command}{}",
                    " ".repeat(w.saturating_sub(command.len() + 3))
                ),
                Style::default().add_modifier(Modifier::BOLD).bg(t.border),
            ),
        ]),
        Line::default(),
        Line::from(vec![
            Span::styled(" ● ", dim),
            Span::styled(clip_width(&cwd, w.saturating_sub(4)), dim),
            Span::styled(format!("  ·  {}", picker.title), dim),
        ]),
        rule(),
        Line::from(vec![
            Span::styled("/ ", Style::default().fg(t.accent)),
            if picker.filter.is_empty() {
                Span::styled("Type to search", dim)
            } else {
                Span::raw(picker.filter.clone())
            },
            Span::styled("▏", Style::default().fg(t.accent)),
        ]),
        rule(),
        Line::default(),
    ];

    // Rows: section headers (only while not filtering) and items.
    let visible = picker.visible();
    let mut rows: Vec<(Option<usize>, Line)> = Vec::new();
    let mut section: Option<String> = None;
    let models = picker.kind == PickerKind::Model;
    let label_w = (w * 2 / 5).clamp(16, 44);
    for (index, item) in visible.iter().enumerate() {
        if picker.filter.is_empty() && item.section != section {
            section.clone_from(&item.section);
            if let Some(name) = &section {
                rows.push((None, Line::from(Span::styled(format!("  {name}"), dim))));
            }
        }
        let selected = index == picker.selected;
        let current = picker.current.as_deref() == Some(item.value.as_str());
        let accent = Style::default().fg(t.accent).add_modifier(Modifier::BOLD);
        let base = if selected { accent } else { Style::default() };
        let label = clip_width(&item.label, label_w);
        let matched = super::app::fuzzy_positions(&picker.filter, &label);
        let mut spans = vec![Span::styled(if selected { "❯ " } else { "  " }, accent)];
        for (position, ch) in label.chars().enumerate() {
            let style = if matched.contains(&position) {
                base.fg(t.accent).add_modifier(Modifier::UNDERLINED)
            } else {
                base
            };
            spans.push(Span::styled(ch.to_string(), style));
        }
        let used: usize = spans.iter().map(|s| s.content.width()).sum();
        spans.push(Span::raw(" ".repeat((label_w + 3).saturating_sub(used))));
        // Markers: current (green), pinned (accent).
        spans.push(Span::styled(
            if current || item.pinned { "✱ " } else { "  " },
            Style::default().fg(if current { t.ok } else { t.accent }),
        ));
        if models && let Some(effort) = item.effort {
            let filled = effort.map_or(0, |level| level + 1);
            let total = crate::config::EFFORTS.len();
            let on = if selected { t.accent } else { t.text };
            spans.push(Span::styled(if selected { "← " } else { "  " }, dim));
            spans.push(Span::styled("■".repeat(filled), Style::default().fg(on)));
            spans.push(Span::styled(
                "■".repeat(total - filled),
                Style::default().fg(t.border),
            ));
            spans.push(Span::styled(if selected { " → " } else { "   " }, dim));
            let label = effort.map_or("default", |level| crate::config::EFFORTS[level]);
            spans.push(Span::styled(
                format!("{:<8}", capitalize(label)),
                if selected { accent } else { dim },
            ));
        }
        if !item.detail.is_empty() {
            let used: usize = spans.iter().map(|s| s.content.width()).sum();
            let room = w.saturating_sub(used + 2);
            if room > 6 {
                spans.push(Span::styled(
                    format!("  {}", clip_width(&item.detail, room)),
                    dim,
                ));
            }
        }
        rows.push((Some(index), Line::from(spans)));
    }
    if let Some(error) = picker.error.as_ref().filter(|_| !visible.is_empty()) {
        rows.push((None, Line::default()));
        rows.push((
            None,
            Line::from(Span::styled(
                format!("  ! {}", clip_width(error, w.saturating_sub(4))),
                Style::default().fg(t.warn),
            )),
        ));
    }
    if picker.loading {
        rows.push((
            None,
            Line::from(vec![
                Span::styled(
                    format!("  {} ", glyphs::spin_frame(now_ms)),
                    Style::default().fg(t.warn),
                ),
                Span::styled("loading models…", dim),
            ]),
        ));
    } else if visible.is_empty() {
        let note = picker.error.clone().unwrap_or_else(|| {
            if models {
                "no match · enter uses what you typed as the model id".into()
            } else {
                "no match".into()
            }
        });
        rows.push((
            None,
            Line::from(Span::styled(
                format!("  {}", clip_width(&note, w)),
                Style::default().fg(t.warn),
            )),
        ));
    }

    // Footer block: price strip for models, legend, key hints.
    let selected_item = visible.get(picker.selected).copied();
    let mut footer: Vec<Line> = Vec::new();
    if models && let Some(item) = selected_item {
        footer.push(Line::default());
        match item.price {
            Some((input, cached, output)) => {
                footer.extend(price_strip(input, cached, output, w.min(60), t));
            }
            None => {
                let mut facts = Vec::new();
                if let Some(window) = item.window {
                    facts.push(super::app::window_label(window));
                }
                if let Some(owner) = &item.owner {
                    facts.push(format!("served by {owner}"));
                }
                facts.push("no price published · usage counted in tokens".into());
                footer.push(Line::from(Span::styled(
                    format!("  {}", facts.join(" · ")),
                    dim,
                )));
            }
        }
        footer.push(Line::default());
        footer.push(Line::from(vec![
            Span::styled("  ✱ ", Style::default().fg(t.ok)),
            Span::styled("current   ", dim),
            Span::styled("✱ ", Style::default().fg(t.accent)),
            Span::styled("pinned", dim),
        ]));
    }
    footer.push(Line::default());
    let hints = match picker.kind {
        PickerKind::Model => {
            "↑↓ select · ←→ reasoning effort · alt+p pin · tab endpoints · ↵ confirm · esc cancel"
        }
        PickerKind::Endpoint => "↑↓ select · tab models · ↵ confirm · esc cancel",
        PickerKind::Settings => "↑↓ select · ↵ change · esc close",
        _ => "↑↓ select · ↵ confirm · esc cancel",
    };
    footer.push(Line::from(Span::styled(
        format!("  {}", clip_width(hints, w)),
        dim,
    )));

    // Fit the list between header and footer, keeping the selected row in view.
    let room = (area.height as usize).saturating_sub(lines.len() + footer.len() + 1);
    let selected_row = rows
        .iter()
        .position(|(index, _)| *index == Some(picker.selected))
        .unwrap_or(0);
    let first = if rows.len() <= room {
        0
    } else {
        selected_row
            .saturating_sub(room.saturating_sub(2) / 2)
            .min(rows.len() - room.saturating_sub(1))
    };
    let take = if rows.len() > room {
        room.saturating_sub(1)
    } else {
        room
    };
    let more_below = first + take < rows.len();
    lines.extend(
        rows.into_iter()
            .skip(first)
            .take(take)
            .map(|(_, line)| line),
    );
    if more_below {
        lines.push(Line::from(Span::styled("  ↓ more below", dim)));
    }
    let pad = (area.height as usize).saturating_sub(lines.len() + footer.len());
    lines.extend(std::iter::repeat_n(Line::default(), pad));
    lines.extend(footer);
    frame.render_widget(
        Paragraph::new(lines),
        Rect {
            x,
            width: area.width.saturating_sub(4),
            ..area
        },
    );
}

fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

/// A cost marker on a green→amber→magenta line (log scale, $0.1–$100 per 1M output tokens),
/// then the three prices.
fn price_strip(
    input: f64,
    cached: f64,
    output: f64,
    width: usize,
    t: super::theme::Theme,
) -> Vec<Line<'static>> {
    let width = width.max(20);
    let position =
        ((output.max(0.1).ln() - 0.1f64.ln()) / (100f64.ln() - 0.1f64.ln())).clamp(0.0, 1.0);
    let knob = (position * (width - 1) as f64).round() as usize;
    let colors = [t.ok, t.ok, t.warn, t.warn, t.tool];
    let mut strip = vec![Span::raw("  ")];
    for i in 0..width {
        if i == knob {
            strip.push(Span::styled(
                "●",
                Style::default().add_modifier(Modifier::BOLD),
            ));
        } else {
            let color = colors[(i * colors.len() / width).min(colors.len() - 1)];
            strip.push(Span::styled("─", Style::default().fg(color)));
        }
    }
    let money = |value: f64| {
        let text = format!("{value:.2}");
        format!("${} / 1M", text.trim_end_matches('0').trim_end_matches('.'))
    };
    let col = width / 3;
    let cell = |text: String| format!("{text:<col$}");
    vec![
        Line::from(strip),
        Line::from(Span::styled(
            format!(
                "  {}{}{}",
                cell("Input".into()),
                cell("Cached input".into()),
                "Output"
            ),
            Style::default().fg(t.dim),
        )),
        Line::from(format!(
            "  {}{}{}",
            cell(money(input)),
            cell(money(cached)),
            money(output)
        )),
    ]
}
