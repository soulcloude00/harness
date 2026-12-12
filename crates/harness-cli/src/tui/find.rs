//! Search the rendered transcript, including tool output in the current display mode.
//! Keep the prompt and selection independent. No session file or model access is needed.
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::{
    Frame,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Borders},
};
use unicode_width::UnicodeWidthStr;

use super::{
    app::{App, columns},
    transcript::clip_width,
    view::{line_with_end, row},
};

pub struct Find {
    query: String,
    initial_scroll: usize,
    matches: Vec<usize>,
    current: usize,
    dirty: bool,
}

impl Find {
    pub fn new(query: &str, initial_scroll: usize) -> Self {
        Self {
            query: query.to_owned(),
            initial_scroll,
            matches: Vec::new(),
            current: 0,
            dirty: true,
        }
    }

    pub fn invalidate(&mut self) {
        self.dirty = true;
    }

    pub fn insert(&mut self, s: &str) {
        self.query.push_str(s.lines().next().unwrap_or_default());
        self.matches.clear();
        self.invalidate();
    }

    fn advance(&mut self, forward: bool) {
        let count = self.matches.len();
        if count > 0 {
            self.current = if forward {
                (self.current + 1) % count
            } else {
                (self.current + count - 1) % count
            };
        }
    }

    pub fn selected(&self) -> Option<usize> {
        self.matches.get(self.current).copied()
    }

    pub fn update(&mut self, app: &mut App, width: usize) {
        if !self.dirty {
            return;
        }
        let previous = self.selected();
        self.matches.clear();
        if !self.query.is_empty() {
            let needle = self.query.to_lowercase();
            let lines = app.transcript_text(width, 0, usize::MAX);
            self.matches.extend(
                lines
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| s.to_lowercase().contains(&needle).then_some(i)),
            );
        }
        self.current = previous
            .and_then(|line| self.matches.binary_search(&line).ok())
            .unwrap_or_else(|| self.matches.len().saturating_sub(1));
        self.dirty = false;
    }
}

impl App {
    pub fn open_find(&mut self, query: &str) {
        if self.blocks.is_empty() && self.streaming.is_empty() {
            self.flash("No conversation to search yet");
            return;
        }
        self.guide = None;
        self.completion = None;
        self.selection = None;
        self.find = Some(Find::new(query, self.scroll));
    }

    pub fn find_key(&mut self, key: KeyEvent) {
        let Some(find) = self.find.as_mut() else {
            return;
        };
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Esc => {
                self.scroll = find.initial_scroll;
                self.find = None;
            }
            KeyCode::Tab => self.find = None,
            KeyCode::Char('f') if ctrl => self.find = None,
            KeyCode::Backspace => {
                find.query.pop();
                find.matches.clear();
                find.invalidate();
            }
            KeyCode::Up | KeyCode::BackTab => find.advance(false),
            KeyCode::Down => find.advance(true),
            KeyCode::Enter => find.advance(!key.modifiers.contains(KeyModifiers::SHIFT)),
            KeyCode::Char(ch) if !ctrl => find.insert(&ch.to_string()),
            _ => {}
        }
    }
}

pub fn draw(frame: &mut Frame, app: &App, area: Rect) {
    let Some(find) = app.find.as_ref() else {
        return;
    };
    let t = app.theme;
    let focus = Style::default().fg(t.accent).add_modifier(Modifier::BOLD);
    let dim = Style::default().fg(t.dim);
    let w = area.width as usize - 4;
    let count = if find.query.is_empty() {
        String::new()
    } else if find.matches.is_empty() {
        "No matches".into()
    } else {
        format!("{} / {}", find.current + 1, find.matches.len())
    };
    let room = w.saturating_sub(count.width() + 2);
    let query = columns(
        &find.query,
        find.query.width().saturating_sub(room),
        usize::MAX,
    );
    let cursor = query.width().min(room) as u16;
    let content = if query.is_empty() && find.query.is_empty() {
        Span::styled(clip_width("Search this conversation", w), dim)
    } else {
        Span::raw(query)
    };
    let hints = if w >= 46 {
        " ↑↓ matches   tab jump   esc cancel "
    } else if w >= 24 {
        " ↑↓   tab jump   esc "
    } else {
        " ↑↓   esc "
    };
    frame.render_widget(
        Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(t.focus))
            .style(Style::default().bg(t.surface))
            .title(Span::styled(" Find ", focus))
            .title_bottom(Line::styled(hints, dim)),
        area,
    );
    frame.render_widget(
        line_with_end(vec![content], vec![Span::styled(count, focus)], w),
        Rect::new(area.x + 2, area.y + 1, w as u16, 1),
    );
    frame.set_cursor_position((area.x + 2 + cursor, area.y + 1));
    let body = app.view_rect;
    let start = find.matches.partition_point(|&r| r < app.view_start);
    for &hit in &find.matches[start..] {
        let offset = hit - app.view_start;
        if offset >= body.height as usize {
            break;
        }
        let style = if !t.illustrated() {
            Style::default().add_modifier(Modifier::REVERSED)
        } else if Some(hit) == find.selected() {
            Style::default().bg(t.selected)
        } else {
            Style::default().bg(t.surface)
        };
        let line = row(body, body.y + offset as u16);
        frame.buffer_mut().set_style(line, style);
        if Some(hit) == find.selected() {
            frame.buffer_mut()[(body.x - 1, line.y)]
                .set_symbol("›")
                .set_style(focus);
        }
    }
}
