//! The command list shares its geometry with the editor. Searchable pickers reserve
//! space for the selection first, then spend spare rows on the selected item's details.
use ratatui::{
    Frame,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders, Clear, Paragraph},
};
use unicode_width::UnicodeWidthStr;

use super::{
    app::{App, Item, PickerKind, fuzzy_positions, window_label},
    theme::Theme,
    transcript::clip_width,
    view::{centered, line_with_end, row},
};

fn panel(t: Theme) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .style(Style::default().fg(t.text).bg(t.surface))
        .border_style(Style::default().fg(t.border))
}

fn highlight(t: Theme) -> Style {
    if t.illustrated() {
        Style::default().bg(t.selected)
    } else {
        Style::default().add_modifier(Modifier::REVERSED)
    }
}

/// Keep the selected item near the middle of a scrolling window.
fn start(index: usize, len: usize, rows: usize) -> usize {
    index.saturating_sub(rows / 2).min(len.saturating_sub(rows))
}

pub fn completion(frame: &mut Frame, app: &mut App, input: Rect) {
    let Some(completion) = &app.completion else {
        return;
    };
    let t = app.theme;
    let total = completion.items.len();
    let above = input.top().saturating_sub(frame.area().y);
    let below = frame.area().bottom().saturating_sub(input.bottom() + 1);
    let down = app.home() && (below > above || below >= (total.min(8) as u16 + 2).min(8));
    let room = if down { below } else { above };
    let rows = (room.saturating_sub(2) as usize).min(8).min(total);
    if rows == 0 {
        return;
    }
    let height = rows as u16 + 2;
    let y = if down {
        input.bottom() + 1
    } else {
        input.top() - height
    };
    let rect = Rect::new(input.x, y, input.width, height);
    let first = start(completion.selected, total, rows);
    let dim = Style::default().fg(t.dim);
    let commands = completion.items[0].label.starts_with('/');
    let arguments = commands && !completion.items[0].value.starts_with('/');
    let title = if arguments && completion.items[0].label.starts_with("/improve") {
        " Harness search "
    } else if completion.items[0].label.starts_with("/cua ") {
        " Computer use "
    } else if commands {
        " Commands "
    } else {
        " Files "
    };
    let mut block = panel(t).title(Span::styled(title, Style::default().fg(t.heading)));
    if rect.width >= 32 {
        block = block.title_top(
            Line::styled(format!(" {} / {} ", completion.selected + 1, total), dim).right_aligned(),
        );
    }
    let below = total.saturating_sub(first + rows);
    if first + below > 0 {
        let note = match (first, below) {
            (0, n) => format!(" ↓ {n} more "),
            (n, 0) => format!(" ↑ {n} more "),
            (a, b) => format!(" ↑ {a}  ↓ {b} more "),
        };
        block = block.title_bottom(Line::styled(note, dim).right_aligned());
    }
    if rect.width >= 58 {
        block = block.title_bottom(Line::styled(" tab insert   enter choose   esc close ", dim));
    }
    frame.render_widget(Clear, rect);
    let list = block.inner(rect);
    frame.render_widget(block, rect);
    let w = list.width as usize;
    let col = if commands && w >= 30 {
        completion
            .items
            .iter()
            .map(|i| i.label.width())
            .max()
            .unwrap_or(0)
            .clamp(
                10,
                if arguments {
                    w.saturating_sub(19).min(42)
                } else {
                    w / 3
                },
            )
    } else {
        w.saturating_sub(4)
    };
    for (i, item) in completion.items.iter().enumerate().skip(first).take(rows) {
        let active = completion.selected == i;
        let base = if active {
            Style::default().fg(t.accent).add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(t.text)
        };
        let mut spans = vec![Span::styled(if active { " › " } else { "   " }, base)];
        let label = clip_width(&item.label, col);
        let len = label.width();
        spans.push(Span::styled(label, base));
        if !item.detail.is_empty() && w > col + 6 {
            spans.push(Span::raw(" ".repeat(col - len + 2)));
            spans.push(Span::styled(clip_width(&item.detail, w - col - 6), dim));
        }
        let rect = row(list, list.y + (i - first) as u16);
        if active {
            frame.buffer_mut().set_style(rect, highlight(t));
        }
        frame.render_widget(Line::from(spans), rect);
        app.menu_rows.push((rect, i));
    }
}

fn model_details(item: &Item, t: Theme, w: usize) -> Vec<Line<'static>> {
    let dim = Style::default().fg(t.dim);
    let mut lines = Vec::new();
    let mut facts = Vec::new();
    if let Some(window) = item.window {
        facts.push(window_label(window));
    }
    if let Some(owner) = &item.owner {
        facts.push(owner.clone());
    }
    if item.pinned {
        facts.push("★ pinned".into());
    }
    if !facts.is_empty() {
        lines.push(Line::styled(clip_width(&facts.join(" · "), w), dim));
    }
    if let Some((input, cached, output)) = item.price {
        let money = |value: f64| {
            let text = format!("{value:.4}");
            format!("${}", text.trim_end_matches('0').trim_end_matches('.'))
        };
        let note = format!(
            "{} in · {} cached · {} out / 1M tokens",
            money(input),
            money(cached),
            money(output)
        );
        lines.push(Line::styled(
            clip_width(&note, w),
            Style::default().fg(t.heading),
        ));
    } else {
        lines.push(Line::styled(
            clip_width("Price unavailable · usage in tokens", w),
            dim,
        ));
    }
    lines
}

fn item_line(
    item: &Item,
    t: Theme,
    filter: &str,
    w: usize,
    active: bool,
    current: bool,
    column: usize,
) -> Line<'static> {
    let dim = Style::default().fg(t.dim);
    let accent = Style::default().fg(t.accent).add_modifier(Modifier::BOLD);
    let base = if active {
        accent
    } else {
        Style::default().fg(t.text)
    };
    let mut spans = vec![Span::styled(if active { "› " } else { "  " }, accent)];
    if current || item.pinned {
        let (icon, color) = if current {
            ("● ", t.ok)
        } else {
            ("★ ", t.heading)
        };
        spans.push(Span::styled(icon, Style::default().fg(color)));
    } else {
        spans.push(Span::raw("  "));
    }
    let mut end = Vec::new();
    if let Some(effort) = item.effort
        && w >= 28
    {
        let level = effort.map_or("default", |i| crate::config::EFFORTS[i]);
        if w >= 68 {
            let fill = effort.map_or(0, |i| i + 1);
            end.push(Span::styled("━".repeat(fill), Style::default().fg(t.tool)));
            end.push(Span::styled(
                "─".repeat(crate::config::EFFORTS.len() - fill),
                Style::default().fg(t.border),
            ));
        }
        let value = if active {
            format!(" ‹ {level:7} ›")
        } else {
            format!("   {level:7}  ")
        };
        end.push(Span::styled(value, if active { accent } else { dim }));
    }
    let avail = w.saturating_sub(4 + end.iter().map(Span::width).sum::<usize>() + 1);
    let label_width = if item.detail.is_empty() || avail < 32 {
        avail
    } else {
        column.min(avail)
    };
    let label = clip_width(&item.label, label_width);
    let matched = fuzzy_positions(filter, &label);
    if matched.is_empty() {
        spans.push(Span::styled(label.clone(), base));
    } else {
        for (index, ch) in label.chars().enumerate() {
            let style = if matched.contains(&index) {
                base.fg(t.accent).add_modifier(Modifier::UNDERLINED)
            } else {
                base
            };
            spans.push(Span::styled(ch.to_string(), style));
        }
    }
    if !item.detail.is_empty() && avail >= label_width + 9 {
        spans.push(Span::raw(" ".repeat(label_width - label.width() + 2)));
        spans.push(Span::styled(
            clip_width(&item.detail, avail - label_width - 2),
            dim,
        ));
    }
    line_with_end(spans, end, w)
}

pub fn picker(frame: &mut Frame, app: &mut App, screen: Rect, spinner: &str) {
    let Some(picker) = app.picker.as_ref() else {
        return;
    };
    let t = app.theme;
    let dim = Style::default().fg(t.dim);
    let accent = Style::default().fg(t.accent).add_modifier(Modifier::BOLD);
    let models = picker.kind == PickerKind::Model;
    let width = screen
        .width
        .saturating_sub(if screen.width >= 54 { 4 } else { 0 })
        .min(if models { 100 } else { 90 });
    let w = width as usize - 4;
    let visible = picker.visible();
    let count = visible.len();
    let focus = picker.selected.min(count.saturating_sub(1));
    let selected = visible.get(focus).copied();
    let mut details = Vec::new();
    if let Some(error) = &picker.error
        && count != 0
    {
        details.push(Line::styled(
            clip_width(error, w),
            Style::default().fg(t.warn),
        ));
    }
    if let Some(item) = selected {
        if models {
            details.extend(model_details(item, t, w));
        } else if w < 64 && !item.detail.is_empty() {
            details.push(Line::styled(clip_width(&item.detail, w), dim));
        }
    }
    let max_height = screen
        .height
        .saturating_sub(if screen.height >= 14 { 2 } else { 0 });
    let divider = u16::from(max_height >= 10);
    let budget = (max_height - 4 - divider) as usize;
    details.truncate(budget.saturating_sub(4));
    let detail_height = details.len() + usize::from(!details.is_empty());
    let list_budget = (budget - detail_height).max(1);
    let mut rows = Vec::new();
    let mut previous = None;
    let mut selected_row = 0;
    for (i, item) in visible.iter().enumerate() {
        if picker.filter.is_empty() && previous != item.section.as_deref() && list_budget > 3 {
            previous = item.section.as_deref();
            if let Some(name) = previous {
                rows.push(Err(name));
            }
        }
        if i == focus {
            selected_row = rows.len();
        }
        rows.push(Ok(i));
    }
    let height = rows.len().clamp(1, list_budget.min(16));
    let total_height = height as u16 + detail_height as u16 + divider + 4;
    let mut rect = centered(screen, width, total_height);
    // The query field must not move as filtering narrows the results.
    let full_height =
        (picker.items.len().min(list_budget.min(16)) as u16 + detail_height as u16 + divider + 4)
            .min(max_height);
    rect.y = rect.y.min(centered(screen, width, full_height).y);
    let first = start(selected_row, rows.len(), height);
    let counter = if count > 0 && w >= 28 {
        format!(" {} / {count} ", focus + 1)
    } else {
        String::new()
    };
    let title = clip_width(&picker.title, w.saturating_sub(counter.width() + 1));
    // Keep the workspace in place behind the picker. Subdue both halves of a
    // landscape pixel, then clear the panel so no editor text shows through.
    for cell in &mut frame.buffer_mut().content {
        let shade = |color| super::dusk::mix(color, t.canvas, 0.72);
        cell.set_fg(shade(cell.fg));
        cell.set_bg(shade(cell.bg));
        if !t.illustrated() {
            cell.set_style(Style::default().add_modifier(Modifier::DIM));
        }
    }
    frame.render_widget(Clear, rect);
    let block = panel(t)
        .title(Span::styled(format!(" {title} "), accent))
        .title_top(Line::styled(counter, dim).right_aligned());
    frame.render_widget(block, rect);
    let area = Rect::new(rect.x + 2, rect.y + 1, width - 4, rect.height - 2);
    let mut y = area.y;
    let query = if picker.filter.is_empty() {
        Span::styled(clip_width("Type to search", w - 2), dim)
    } else {
        let query = &picker.filter;
        let suffix = super::app::columns(query, query.width().saturating_sub(w - 3), usize::MAX);
        Span::styled(suffix, Style::default().fg(t.text))
    };
    let cursor = if picker.filter.is_empty() {
        0
    } else {
        query.width()
    };
    frame.render_widget(
        Line::from(vec![Span::styled("/ ", accent), query]),
        row(area, y),
    );
    frame.set_cursor_position((area.x + 2 + cursor as u16, y));
    y += 1;
    let rule = || Line::styled("─".repeat(w), Style::default().fg(t.border));
    if divider == 1 {
        frame.render_widget(rule(), row(area, y));
        y += 1;
    }
    let column = match picker.kind {
        PickerKind::Model => (w * 2 / 5).clamp(16, 42),
        PickerKind::Endpoint => 18,
        PickerKind::Settings => (w / 2).min(40),
        _ => w / 2,
    };
    if rows.is_empty() {
        let note = if picker.loading {
            format!("{spinner} Loading models…")
        } else if let Some(error) = &picker.error {
            error.clone()
        } else if models {
            "No match · enter uses this model ID".into()
        } else {
            "No matches".into()
        };
        frame.render_widget(
            Line::styled(clip_width(&note, w), Style::default().fg(t.warn)),
            row(area, y),
        );
    }
    for (offset, entry) in rows.iter().skip(first).take(height).enumerate() {
        let here = row(area, y + offset as u16);
        match *entry {
            Err(section) => frame.render_widget(Line::styled(clip_width(section, w), dim), here),
            Ok(i) => {
                let item = visible[i];
                let active = i == focus;
                let current = picker.current.as_deref() == Some(item.value.as_str());
                if active {
                    frame.buffer_mut().set_style(here, highlight(t));
                }
                frame.render_widget(
                    item_line(item, t, &picker.filter, w, active, current, column),
                    here,
                );
                app.menu_rows.push((here, i));
            }
        }
    }
    y += height as u16;
    if !details.is_empty() {
        frame.render_widget(rule(), row(area, y));
        y += 1;
        for line in details {
            frame.render_widget(line, row(area, y));
            y += 1;
        }
    }
    let hints = match picker.kind {
        PickerKind::Model if w >= 72 => {
            "↑↓ select   ←→ effort   alt+p pin   tab endpoints   ↵ use   esc close"
        }
        PickerKind::Model if w >= 47 => "←→ effort   tab endpoints   ↵ use   esc close",
        PickerKind::Endpoint if w >= 44 => "↑↓ select   tab models   ↵ use   esc close",
        PickerKind::Settings if w >= 32 => "↑↓ select   ↵ change   esc close",
        _ if w >= 32 => "↑↓ select   ↵ choose   esc close",
        _ => "↵ use  esc close",
    };
    frame.render_widget(
        Paragraph::new(Line::styled(clip_width(hints, w), dim)),
        row(area, y),
    );
}

/// A live, non-committing preview. The active selection owns its own canvas,
/// foreground, shortcuts and landscape without changing cached transcript lines.
pub fn themes(frame: &mut Frame, app: &mut App, screen: Rect, t: Theme, ms: u128) {
    use super::theme::Scene;
    let Some(picker) = &app.picker else {
        return;
    };
    let visible = picker.visible();
    let focus = picker.selected.min(visible.len().saturating_sub(1));
    let count = Scene::ALL.len() as u16;
    let spacing = if screen.height >= 39 { 2 } else { 1 };
    let height = (count * spacing + 5).min(screen.height);
    let room = screen.height - height;
    let art = if room >= 6 {
        room.saturating_sub(1).min(screen.width / 5)
    } else {
        0
    };
    let y = screen.y + (room - art) / 2;
    if art > 0 {
        if t.illustrated() {
            super::dusk::draw(frame, Rect::new(screen.x, y, screen.width, art), ms, t);
        } else {
            let sample = Line::from(vec![
                Span::styled("◈ arh   ", Style::default().fg(t.accent)),
                Span::styled("Your terminal palette", Style::default().fg(t.dim)),
            ])
            .centered();
            frame.render_widget(sample, row(screen, y + art / 2));
        }
    }
    let mut list = centered(screen, screen.width.min(92), height);
    list.y = y + art;
    let w = list.width as usize;
    let dim = Style::default().fg(t.dim);
    let accent = Style::default().fg(t.accent).add_modifier(Modifier::BOLD);
    let filter = if picker.filter.is_empty() {
        "Theme".to_string()
    } else {
        format!("Theme   /{}", picker.filter)
    };
    frame.render_widget(
        line_with_end(
            vec![Span::styled(clip_width(&filter, w), accent)],
            vec![Span::styled("type to filter", dim)],
            w,
        ),
        row(list, list.y),
    );
    let available = (height - 4) / spacing;
    let first = start(focus, visible.len(), available as usize);
    let mut y = list.y + 2;
    if visible.is_empty() {
        frame.render_widget(Line::styled("No matches", dim), row(list, y));
    }
    for (index, item) in visible
        .iter()
        .enumerate()
        .skip(first)
        .take(available as usize)
    {
        let Some(scene) = Scene::parse(&item.value) else {
            continue;
        };
        let sample = scene.theme();
        let active = index == focus;
        let rect = row(list, y);
        let mut spans = vec![
            Span::styled(if active { "› " } else { "  " }, accent),
            Span::styled(
                format!("{:<13}", scene.name()),
                if active {
                    accent
                } else {
                    Style::default().fg(t.text)
                },
            ),
            Span::styled(
                if scene == app.theme.scene {
                    "● "
                } else {
                    "  "
                },
                dim,
            ),
        ];
        if w >= 34 {
            for color in [sample.accent, sample.heading, sample.ok, sample.link] {
                spans.push(Span::styled("██", Style::default().fg(color)));
            }
        }
        if w >= 49 {
            spans.push(Span::styled(
                format!("   {}", clip_width(&item.detail, w - 29)),
                dim,
            ));
        }
        if active {
            frame.buffer_mut().set_style(rect, highlight(t));
        }
        frame.render_widget(Line::from(spans), rect);
        app.menu_rows.push((rect, index));
        y += spacing;
    }
    let hint = if w >= 43 {
        "↑ ↓ preview    ↵ save    esc cancel"
    } else if w >= 27 {
        "↑↓ move  ↵ save  esc back"
    } else {
        "↵ save  esc back"
    };
    frame.render_widget(Line::styled(hint, dim), row(list, list.bottom() - 1));
}
