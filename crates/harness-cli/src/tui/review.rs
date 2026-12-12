//! Read-only inspection of the files that /revert would restore. The worker
//! owns all Git I/O. Dropping a review also drops its receiver, so late output
//! never replaces another review or the user's draft.
use super::{
    app::App,
    theme::Theme,
    transcript::clip_width,
    view::{line_with_end, row},
};
use crate::checkpoint::{Change, Changes, Checkpoints};
use crossterm::event::{KeyCode, MouseButton, MouseEvent, MouseEventKind};
use ratatui::{
    Frame,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::Paragraph,
};
use std::sync::mpsc::{self, Receiver, TryRecvError};

/// Only compute statistics for a visible side panel after the turn finishes.
/// Changing sessions, starting another prompt, or refreshing a review drops
/// the old receiver so a late result can never replace the newer comparison.
pub enum Summary {
    Queued(Checkpoints, String),
    Loading(Receiver<Result<Changes, String>>),
    Ready(Changes),
    Unavailable,
}

impl Summary {
    pub fn poll(&mut self) -> bool {
        match self {
            Self::Queued(store, commit) => {
                let store = store.clone();
                let commit = commit.clone();
                let (tx, rx) = mpsc::channel();
                std::thread::spawn(move || {
                    let _ = tx.send(store.summary(&commit));
                });
                *self = Self::Loading(rx);
            }
            Self::Loading(rx) => match rx.try_recv() {
                Ok(Ok(changes)) => *self = Self::Ready(changes),
                Err(TryRecvError::Empty) => return false,
                _ => *self = Self::Unavailable,
            },
            _ => return false,
        }
        true
    }
}

pub struct Review {
    focus: Option<String>,
    count: usize,
    pending: Option<Receiver<Result<Changes, String>>>,
    result: Result<Changes, String>,
    index: usize,
    scroll: usize,
    page: usize,
    width: usize,
    lines: Vec<Line<'static>>,
    hunks: Vec<usize>,
    file_rows: Vec<(Rect, usize)>,
    split: bool,
}

impl App {
    pub fn poll_review(&mut self) -> bool {
        let Some(review) = self.review.as_mut() else {
            return false;
        };
        if !review.poll() {
            return false;
        }
        if review.count == 1
            && let Ok(changes) = &review.result
        {
            self.change_summary = Some(Summary::Ready(Changes {
                files: changes
                    .files
                    .iter()
                    .map(|file| Change {
                        path: file.path.clone(),
                        lines: file.lines,
                        patch: String::new(),
                    })
                    .collect(),
                truncated: changes.truncated,
            }));
        }
        true
    }

    pub fn open_review(&mut self, arg: &str) {
        self.review_path(arg, None);
    }

    pub fn review_path(&mut self, arg: &str, focus: Option<String>) {
        let count = match arg {
            "" => 1,
            arg => match arg.parse::<usize>() {
                Ok(n) if n > 0 => n,
                _ => {
                    self.flash("Use /review or /review N");
                    return;
                }
            },
        };
        if self.running {
            self.flash("Review is available when this turn finishes");
            return;
        }
        if let Some(reason) = self.checkpoint_error.as_ref() {
            self.flash(format!("Review unavailable · {reason}"));
            return;
        }
        let Some((commit, _)) = self.checkpoints.iter().rev().nth(count - 1) else {
            self.flash(if self.checkpoints.is_empty() {
                "No checkpoints in this session yet"
            } else {
                "That many checkpoints aren't available"
            });
            return;
        };
        let Some(store) = self.checkpoint_store.clone() else {
            self.flash("No checkpoint store in this session");
            return;
        };
        let commit = commit.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(store.review(&commit));
        });
        let mut review = Review::new(count, rx, focus);
        if let Some(previous) = &self.review {
            review.split = previous.split;
            review.scroll = previous.scroll;
        }
        self.review = Some(review);
    }

    pub fn review_key(&mut self, code: KeyCode) {
        let Some(review) = &mut self.review else {
            return;
        };
        match code {
            KeyCode::Esc | KeyCode::Char('q') => self.review = None,
            KeyCode::Char('r') if review.pending.is_none() => {
                let count = review.count;
                let focus = review
                    .result
                    .as_ref()
                    .ok()
                    .and_then(|changes| changes.files.get(review.index))
                    .map(|file| file.path.clone());
                self.review_path(&count.to_string(), focus);
            }
            _ => review.navigate(code),
        }
    }
}

impl Review {
    fn new(
        count: usize,
        pending: Receiver<Result<Changes, String>>,
        focus: Option<String>,
    ) -> Self {
        Self {
            count,
            focus,
            pending: Some(pending),
            result: Ok(Changes::default()),
            index: 0,
            scroll: 0,
            page: 1,
            width: 0,
            lines: Vec::new(),
            hunks: Vec::new(),
            file_rows: Vec::new(),
            split: true,
        }
    }

    pub fn poll(&mut self) -> bool {
        let Some(rx) = &self.pending else {
            return false;
        };
        self.result = match rx.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return false,
            Err(TryRecvError::Disconnected) => Err("The review worker stopped.".into()),
        };
        self.pending = None;
        if let Some(path) = self.focus.take()
            && let Ok(changes) = &self.result
        {
            self.index = changes
                .files
                .iter()
                .position(|file| file.path == path)
                .unwrap_or(0);
        }
        true
    }

    fn select(&mut self, index: usize) {
        let n = self
            .result
            .as_ref()
            .map_or(0, |changes| changes.files.len());
        if n > 0 && self.index != index % n {
            self.index = index % n;
            self.scroll = 0;
            self.width = 0;
            self.hunks.clear();
            self.lines.clear();
        }
    }

    fn navigate(&mut self, key: KeyCode) {
        use KeyCode::*;
        let end = self.lines.len().saturating_sub(self.page);
        match key {
            Char('s') if self.width >= SPLIT_WIDTH => {
                self.split = !self.split;
                self.width = 0;
                self.scroll = 0;
            }
            Right | Tab | Char('l') => self.select(self.index + 1),
            Left | BackTab | Char('h') => {
                let n = self.result.as_ref().map_or(0, |c| c.files.len());
                self.select((self.index + n).saturating_sub(1));
            }
            Up | Char('k') => self.scroll = self.scroll.saturating_sub(1),
            Down | Char('j') => self.scroll = (self.scroll + 1).min(end),
            PageDown => self.scroll = (self.scroll + self.page).min(end),
            PageUp => self.scroll = self.scroll.saturating_sub(self.page),
            Home => self.scroll = 0,
            End => self.scroll = end,
            Char(']') => {
                self.scroll = self
                    .hunks
                    .iter()
                    .copied()
                    .find(|i| *i > self.scroll)
                    .unwrap_or(end)
                    .min(end)
            }
            Char('[') => {
                self.scroll = self
                    .hunks
                    .iter()
                    .copied()
                    .rev()
                    .find(|i| *i < self.scroll)
                    .unwrap_or(0)
            }
            _ => {}
        }
    }

    pub fn mouse(&mut self, event: MouseEvent) {
        let file = self
            .file_rows
            .iter()
            .find(|(r, _)| r.contains((event.column, event.row).into()))
            .map(|(_, i)| *i);
        match (event.kind, file) {
            (MouseEventKind::Down(MouseButton::Left), Some(i)) => self.select(i),
            (MouseEventKind::ScrollDown, Some(_)) => self.navigate(KeyCode::Right),
            (MouseEventKind::ScrollUp, Some(_)) => self.navigate(KeyCode::Left),
            (MouseEventKind::ScrollUp, None) => self.scroll = self.scroll.saturating_sub(3),
            (MouseEventKind::ScrollDown, None) => {
                self.scroll = (self.scroll + 3).min(self.lines.len().saturating_sub(self.page))
            }
            _ => {}
        }
    }

    pub fn draw(&mut self, frame: &mut Frame, area: Rect, t: Theme) {
        let dim = Style::default().fg(t.dim);
        let strong = Style::default().fg(t.accent).add_modifier(Modifier::BOLD);
        let w = area.width as usize;
        let title = if self.count == 1 {
            "Review · since last prompt".into()
        } else {
            format!("Review · last {} prompts", self.count)
        };
        let status = match &self.result {
            _ if self.pending.is_some() => Some("Comparing the workspace with the checkpoint…"),
            Err(message) => Some(message.as_str()),
            Ok(changes) if changes.files.is_empty() => {
                Some("No file changes since this checkpoint.")
            }
            _ => None,
        };
        let y = area.top();
        let hint = match w {
            108..
                if self.split
                    && (w >= 144 || self.result.as_ref().is_ok_and(|c| c.files.len() == 1)) =>
            {
                "← → files    ↑ ↓ scroll    [ ] hunks    s unified    r refresh    esc back"
            }
            108.. if w >= 144 || self.result.as_ref().is_ok_and(|c| c.files.len() == 1) => {
                "← → files    ↑ ↓ scroll    [ ] hunks    s split    r refresh    esc back"
            }
            82.. => "← → files    ↑ ↓ scroll    [ ] hunks    r refresh    esc back",
            54.. => "← → files   ↑ ↓ scroll   r refresh   esc back",
            30.. => "← → files   ↑ ↓ scroll   esc",
            _ => "← → files   esc",
        };
        frame.render_widget(Line::styled(hint, dim), row(area, area.bottom() - 1));
        self.file_rows.clear();
        if let Some(status) = status {
            frame.render_widget(Line::styled(title, strong), row(area, y));
            frame.render_widget(Line::styled(clip_width(status, w), dim), row(area, y + 2));
            return;
        }
        let changes = self.result.as_ref().expect("errors shown above");
        let total = changes.files.len();
        let file = &changes.files[self.index];
        let count = format!("{} / {}", self.index + 1, total);
        let name = clip_width(&title, w.saturating_sub(count.len() + 1));
        frame.render_widget(
            line_with_end(
                vec![Span::styled(name, strong)],
                vec![Span::styled(count, dim)],
                w,
            ),
            row(area, y),
        );
        let rule = || Line::styled("─".repeat(w), Style::default().fg(t.border));
        frame.render_widget(rule(), row(area, y + 1));
        let mut panel = Rect::new(area.x, y + 2, area.width, area.height - 4);
        if w >= 88 && total > 1 {
            let columns = (area.width / 4).clamp(28, 42);
            let rows = panel.height as usize;
            let start = self
                .index
                .saturating_sub(rows / 2)
                .min(total.saturating_sub(rows));
            for (n, entry) in changes.files.iter().enumerate().skip(start).take(rows) {
                let rect = Rect::new(area.x, panel.y + (n - start) as u16, columns - 2, 1);
                let active = self.index == n;
                let lead = if active { "› " } else { "  " };
                let style = if active {
                    Style::default().fg(t.text).bg(t.selected)
                } else {
                    dim
                };
                let mut line = super::sidebar::change_line(entry, rect.width as usize - 2, t);
                line.spans
                    .insert(0, Span::styled(lead, Style::default().fg(t.accent)));
                frame.render_widget(Paragraph::new(line).style(style), rect);
                self.file_rows.push((rect, n));
            }
            panel.x += columns;
            panel.width -= columns;
        }
        let width = panel.width as usize;
        let stats = match file.lines {
            Some((added, removed)) => vec![
                Span::styled(format!("+{added} "), Style::default().fg(t.add)),
                Span::styled(format!("−{removed}"), Style::default().fg(t.del)),
            ],
            None => vec![Span::styled("binary", dim)],
        };
        let room = width.saturating_sub(2 + stats.iter().map(Span::width).sum::<usize>());
        frame.render_widget(
            line_with_end(
                vec![Span::styled(
                    super::home::path_label(&file.path, room),
                    strong,
                )],
                stats,
                width,
            ),
            row(panel, panel.y),
        );
        self.page = panel.height as usize - 1;
        if self.width != width {
            self.width = width;
            (self.lines, self.hunks) = patch_lines(file, width, t, PREVIEW_ROWS, self.split);
        }
        self.scroll = self.scroll.min(self.lines.len().saturating_sub(self.page));
        for (i, line) in self
            .lines
            .iter()
            .skip(self.scroll)
            .take(self.page)
            .enumerate()
        {
            frame.render_widget(line.clone(), row(panel, panel.y + 1 + i as u16));
        }
        let mut next_y =
            panel.y + 2 + self.lines.len().saturating_sub(self.scroll).min(self.page) as u16;
        // Show as many short patches as fit beneath the focused one. Each title
        // is also a click target, including in a terminal without a file list.
        for (i, next) in changes.files.iter().enumerate().skip(self.index + 1) {
            if next_y + 3 > panel.bottom() {
                break;
            }
            let title = row(panel, next_y);
            frame.render_widget(super::sidebar::change_line(next, width, t), title);
            self.file_rows.push((title, i));
            next_y += 1;
            let room = (panel.bottom() - next_y) as usize;
            let (preview, _) = patch_lines(next, width, t, room, self.split);
            for line in preview.into_iter().take(room) {
                frame.render_widget(line, row(panel, next_y));
                next_y += 1;
            }
            next_y += 1;
        }
        let info = if changes.truncated {
            "Preview limited to 2 MiB".to_string()
        } else {
            format!(
                "{}–{} of {}",
                self.scroll + 1,
                (self.scroll + self.page).min(self.lines.len()),
                self.lines.len()
            )
        };
        frame.render_widget(
            Line::styled(clip_width(&info, w), dim).right_aligned(),
            row(area, area.bottom() - 2),
        );
    }
}

fn range_start(token: Option<&str>) -> usize {
    token
        .and_then(|s| s.get(1..))
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

const PREVIEW_ROWS: usize = 12_000;
const SPLIT_WIDTH: usize = 108;

fn clean(line: &str) -> String {
    line.chars()
        .map(|c| if c == '\t' || !c.is_control() { c } else { ' ' })
        .collect()
}

/// Wrap the two halves independently. Extra continuation rows in one half
/// never displace the next pair of lines.
fn paired_lines(
    out: &mut Vec<Line<'static>>,
    before: Option<(usize, &str)>,
    after: Option<(usize, &str)>,
    width: usize,
    t: Theme,
    limit: usize,
) {
    let half = (width - 3) / 2;
    let dim = Style::default().fg(t.dim);
    let side = |line: Option<(usize, &str)>, color| {
        let Some((number, text)) = line else {
            return Vec::new();
        };
        let style = if text.starts_with(['-', '+']) {
            Style::default().fg(color)
        } else {
            dim.fg(t.text)
        };
        super::markdown::hard_wrap(&clean(text), half - 7)
            .into_iter()
            .take(limit.saturating_sub(out.len()))
            .enumerate()
            .map(|(i, code)| {
                let gutter = if i == 0 {
                    format!("{number:>6} ")
                } else {
                    "       ".into()
                };
                Line::from(vec![Span::styled(gutter, dim), Span::styled(code, style)])
            })
            .collect::<Vec<_>>()
    };
    let mut left = side(before, t.del).into_iter();
    let mut right = side(after, t.add).into_iter();
    for _ in 0..left.len().max(right.len()) {
        let mut line = left.next().unwrap_or_default();
        let pad = half.saturating_sub(line.width());
        line.spans.push(Span::styled(
            format!("{} │ ", " ".repeat(pad)),
            dim.fg(t.border),
        ));
        if let Some(right) = right.next() {
            line.spans.extend(right.spans);
        }
        out.push(line);
    }
}

fn patch_lines(
    file: &Change,
    width: usize,
    t: Theme,
    limit: usize,
    split: bool,
) -> (Vec<Line<'static>>, Vec<usize>) {
    let dim = Style::default().fg(t.dim);
    let mut lines = Vec::new();
    let mut hunks = Vec::new();
    let (mut old, mut new) = (0, 0);
    let gutter = if width >= 54 { 13 } else { 0 };
    let split = split && width >= SPLIT_WIDTH && matches!(file.lines, Some((1.., 1..)));
    let limit = limit.saturating_add(1);
    let mut source = file.patch.lines().peekable();
    while let Some(raw) = source.next() {
        if lines.len() >= limit {
            break;
        }
        let safe = clean(raw);
        if let Some(range) = safe.strip_prefix("@@ ") {
            let mut tokens = range.split_whitespace();
            old = range_start(tokens.next());
            new = range_start(tokens.next());
            hunks.push(lines.len());
            let title = if split {
                let half = (width - 3) / 2;
                let before = format!(" Before  ·  line {old}");
                format!("{before:<half$} │  After  ·  line {new}")
            } else {
                clip_width(&safe, width)
            };
            lines.push(Line::styled(
                title,
                Style::default().fg(t.heading).bg(t.surface),
            ));
            continue;
        }
        if hunks.is_empty() || safe.starts_with('\\') {
            if !["index ", "--- ", "+++ "]
                .iter()
                .any(|p| safe.starts_with(p))
            {
                lines.push(Line::styled(clip_width(&safe, width), dim));
            }
            continue;
        }
        if split {
            if raw.starts_with('-') {
                // Git emits all deletions followed by all additions in a run.
                let mut removed = vec![raw];
                while let Some(row) = source.next_if(|s| s.starts_with('-')) {
                    if removed.len() < limit {
                        removed.push(row);
                    }
                }
                for previous in removed {
                    if lines.len() >= limit {
                        break;
                    }
                    let replacement = source
                        .next_if(|s| s.starts_with('+'))
                        .map(|text| (new, text));
                    paired_lines(
                        &mut lines,
                        Some((old, previous)),
                        replacement,
                        width,
                        t,
                        limit,
                    );
                    old += 1;
                    new += usize::from(replacement.is_some());
                }
            } else {
                let previous = (!raw.starts_with('+')).then_some((old, raw));
                paired_lines(&mut lines, previous, Some((new, raw)), width, t, limit);
                old += usize::from(previous.is_some());
                new += 1;
            }
            continue;
        }
        let (stamp, color) = match safe.as_bytes().first() {
            Some(b'+') => (format!("      {new:>5}  "), t.add),
            Some(b'-') => (format!("{old:>5}        "), t.del),
            _ => (format!("{old:>5} {new:>5}  "), t.text),
        };
        if !safe.starts_with('+') {
            old += 1;
        }
        if !safe.starts_with('-') {
            new += 1;
        }
        for (index, part) in super::markdown::hard_wrap(&safe, width - gutter)
            .into_iter()
            .take(limit - lines.len())
            .enumerate()
        {
            let mut spans = Vec::new();
            if gutter > 0 {
                spans.push(Span::styled(
                    if index == 0 {
                        stamp.clone()
                    } else {
                        " ".repeat(gutter)
                    },
                    dim,
                ));
            }
            spans.push(Span::styled(part, Style::default().fg(color)));
            lines.push(Line::from(spans));
        }
    }
    if lines.len() > PREVIEW_ROWS {
        lines[PREVIEW_ROWS] = Line::styled("Long diff · preview limited to 12,000 lines", dim);
        hunks.retain(|&n| n < PREVIEW_ROWS);
    }
    if lines.is_empty() {
        lines.push(Line::styled("No text preview", dim));
    }
    (lines, hunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_diffs_align_unequal_edits_and_follow_hunks() {
        let file = Change {
            path: "test.rs".into(),
            lines: Some((3, 3)),
            patch: format!(
                "@@ -20,4 +20,3 @@\n shared\n-a\n-{}\n+c\n end\n@@ -42 +41,2 @@\n-old\n+new\n+extra\n",
                "字".repeat(90)
            ),
        };
        for (width, split) in [
            (20, true),
            (90, true),
            (112, true),
            (160, false),
            (160, true),
        ] {
            let (lines, hunks) = patch_lines(&file, width, Theme::default(), PREVIEW_ROWS, split);
            let texts = lines.iter().map(Line::to_string).collect::<Vec<_>>();
            assert!(lines.iter().all(|line| line.width() <= width));
            assert_eq!(hunks.len(), 2);
            assert_eq!(texts[0].contains("Before"), split && width >= SPLIT_WIDTH);
            if split && width >= SPLIT_WIDTH {
                assert!(
                    texts
                        .iter()
                        .any(|line| line.contains("-a") && line.contains("+c"))
                );
                assert!(
                    texts
                        .iter()
                        .any(|line| line.contains("-old") && line.contains("+new"))
                );
                assert!(texts.iter().any(|line| line.contains("42 +extra")));
            }
            assert!(texts.iter().any(|line| line.contains("+extra")));
            assert_eq!(
                texts
                    .iter()
                    .map(|line| line.matches('字').count())
                    .sum::<usize>(),
                90
            );
        }
    }

    #[test]
    fn same_width_file_switches_rebuild_the_patch_and_limit_long_rows() {
        let (tx, rx) = mpsc::channel();
        let files = ["short".to_string(), "A".repeat(500_000)]
            .into_iter()
            .enumerate()
            .map(|(i, s)| Change {
                path: format!("file{i}"),
                lines: Some((1, 0)),
                patch: format!("@@ -0,0 +1 @@\n+{s}\n"),
            })
            .collect();
        tx.send(Ok(Changes {
            files,
            truncated: false,
        }))
        .unwrap();
        let mut review = Review::new(1, rx, None);
        assert!(review.poll());
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(26, 10)).unwrap();
        let mut render = |r: &mut Review| {
            terminal
                .draw(|f| r.draw(f, f.area(), Theme::default()))
                .unwrap();
        };
        render(&mut review);
        assert!(review.lines[1].to_string().contains("+short"));
        review.navigate(KeyCode::Right);
        render(&mut review);
        assert_eq!(review.lines.len(), PREVIEW_ROWS + 1);
        review.navigate(KeyCode::End);
        assert_eq!(review.scroll, review.lines.len() - review.page);
        review.navigate(KeyCode::Left);
        assert_eq!(review.scroll, 0);
        render(&mut review);
        assert_eq!(review.lines.len(), 2);
    }
}
