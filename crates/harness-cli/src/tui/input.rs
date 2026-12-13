//! The prompt editor: a multi-line buffer with a char-indexed cursor, word motions, history, and
//! layout that maps the cursor to a screen position under hard wrapping.

use unicode_width::UnicodeWidthChar;

#[derive(Clone, Debug, Default)]
pub struct Editor {
    chars: Vec<char>,
    cursor: usize,
    history: Vec<String>,
    /// Position while browsing history; `None` when editing a fresh line.
    browsing: Option<usize>,
    draft: String,
}

impl Editor {
    pub fn text(&self) -> String {
        self.chars.iter().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// Recognise the command the same way as submit, before wrapping the display.
    pub fn entering_key(&self) -> bool {
        let mut chars = self.chars.iter().copied().skip_while(|c| c.is_whitespace());
        chars.next() == Some('/')
            && chars
                .skip_while(|c| c.is_whitespace())
                .take_while(|c| !c.is_whitespace())
                .eq("key".chars())
    }

    #[cfg(test)]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn set(&mut self, text: &str) {
        self.chars = text.chars().collect();
        self.cursor = self.chars.len();
    }

    pub fn clear(&mut self) {
        self.chars.clear();
        self.cursor = 0;
        self.browsing = None;
    }

    pub fn insert(&mut self, text: &str) {
        for ch in text.chars() {
            // Normalise pasted CRLF and tabs.
            if ch == '\r' {
                continue;
            }
            let ch = if ch == '\t' { ' ' } else { ch };
            self.chars.insert(self.cursor, ch);
            self.cursor += 1;
        }
        self.browsing = None;
    }

    pub fn backspace(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.chars.remove(self.cursor);
        }
    }

    pub fn delete(&mut self) {
        if self.cursor < self.chars.len() {
            self.chars.remove(self.cursor);
        }
    }

    pub fn left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    pub fn right(&mut self) {
        self.cursor = (self.cursor + 1).min(self.chars.len());
    }

    pub fn home(&mut self) {
        self.cursor = self.line_start(self.cursor);
    }

    pub fn end(&mut self) {
        let mut i = self.cursor;
        while i < self.chars.len() && self.chars[i] != '\n' {
            i += 1;
        }
        self.cursor = i;
    }

    pub fn word_left(&mut self) {
        while self.cursor > 0 && self.chars[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
        }
        while self.cursor > 0 && !self.chars[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
        }
    }

    pub fn word_right(&mut self) {
        let n = self.chars.len();
        while self.cursor < n && self.chars[self.cursor].is_whitespace() {
            self.cursor += 1;
        }
        while self.cursor < n && !self.chars[self.cursor].is_whitespace() {
            self.cursor += 1;
        }
    }

    /// Delete the word before the cursor (ctrl+w).
    pub fn delete_word(&mut self) {
        let end = self.cursor;
        self.word_left();
        self.chars.drain(self.cursor..end);
    }

    /// Delete from the start of the line to the cursor (ctrl+u).
    pub fn delete_to_line_start(&mut self) {
        let start = self.line_start(self.cursor);
        let start = if start == self.cursor && start > 0 {
            start - 1
        } else {
            start
        };
        self.chars.drain(start..self.cursor);
        self.cursor = start;
    }

    /// Delete from the cursor to the end of the line (ctrl+k).
    pub fn delete_to_line_end(&mut self) {
        let mut end = self.cursor;
        while end < self.chars.len() && self.chars[end] != '\n' {
            end += 1;
        }
        if end == self.cursor && end < self.chars.len() {
            end += 1;
        }
        self.chars.drain(self.cursor..end);
    }

    fn line_start(&self, from: usize) -> usize {
        let mut i = from;
        while i > 0 && self.chars[i - 1] != '\n' {
            i -= 1;
        }
        i
    }

    pub fn on_first_line(&self) -> bool {
        !self.chars[..self.cursor].contains(&'\n')
    }

    pub fn on_last_line(&self) -> bool {
        !self.chars[self.cursor..].contains(&'\n')
    }

    /// Move to the same column on the previous logical line.
    pub fn up(&mut self) {
        let start = self.line_start(self.cursor);
        if start == 0 {
            return;
        }
        let column = self.cursor - start;
        let prev_start = self.line_start(start - 1);
        let prev_len = start - 1 - prev_start;
        self.cursor = prev_start + column.min(prev_len);
    }

    /// Move to the same column on the next logical line.
    pub fn down(&mut self) {
        let start = self.line_start(self.cursor);
        let column = self.cursor - start;
        let mut next = self.cursor;
        while next < self.chars.len() && self.chars[next] != '\n' {
            next += 1;
        }
        if next >= self.chars.len() {
            return;
        }
        let next_start = next + 1;
        let mut next_end = next_start;
        while next_end < self.chars.len() && self.chars[next_end] != '\n' {
            next_end += 1;
        }
        self.cursor = next_start + column.min(next_end - next_start);
    }

    /// Record a submitted entry (deduplicating consecutive repeats).
    pub fn remember(&mut self, entry: &str) {
        if !entry.trim().is_empty() && self.history.last().map(String::as_str) != Some(entry) {
            self.history.push(entry.to_string());
        }
        self.browsing = None;
    }

    pub fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let index = match self.browsing {
            None => {
                self.draft = self.text();
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.browsing = Some(index);
        let entry = self.history[index].clone();
        self.set(&entry);
        self.browsing = Some(index);
    }

    pub fn history_next(&mut self) {
        let Some(index) = self.browsing else {
            return;
        };
        if index + 1 >= self.history.len() {
            let draft = std::mem::take(&mut self.draft);
            self.set(&draft);
            self.browsing = None;
        } else {
            let entry = self.history[index + 1].clone();
            self.set(&entry);
            self.browsing = Some(index + 1);
        }
    }

    /// Completion replaces a word, except for the multi-word search menu.
    /// Its items carry the entire argument (e.g. "plan compare guided").
    pub fn current_token(&self) -> (usize, String) {
        let search = "/improve ";
        if self.cursor == self.chars.len()
            && self
                .chars
                .iter()
                .copied()
                .take(search.len())
                .eq(search.chars())
        {
            return (search.len(), self.chars[search.len()..].iter().collect());
        }
        let mut start = self.cursor;
        while start > 0 && !self.chars[start - 1].is_whitespace() {
            start -= 1;
        }
        (start, self.chars[start..self.cursor].iter().collect())
    }

    /// Replace the token ending at the cursor with `replacement`.
    pub fn replace_token(&mut self, replacement: &str) {
        let (start, _) = self.current_token();
        self.chars.drain(start..self.cursor);
        self.cursor = start;
        self.insert(replacement);
    }

    /// Hard-wrap to `width` columns. Returns visual lines and the cursor's (row, column).
    pub fn layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let width = width.max(2);
        let mut lines = vec![String::new()];
        let mut used = 0usize;
        let mut cursor = (0, 0);
        for (index, ch) in self.chars.iter().enumerate() {
            if *ch == '\n' {
                if index == self.cursor {
                    cursor = (lines.len() - 1, used);
                }
                lines.push(String::new());
                used = 0;
                continue;
            }
            let w = ch.width().unwrap_or(0);
            if used + w > width {
                lines.push(String::new());
                used = 0;
            }
            if index == self.cursor {
                cursor = (lines.len() - 1, used);
            }
            lines.last_mut().expect("at least one line").push(*ch);
            used += w;
        }
        if self.cursor >= self.chars.len() {
            if used >= width {
                lines.push(String::new());
                used = 0;
            }
            cursor = (lines.len() - 1, used);
        }
        (lines, cursor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_and_moves_by_word_and_line() {
        let mut editor = Editor::default();
        editor.insert("hello world");
        editor.word_left();
        assert_eq!(editor.cursor(), 6);
        editor.delete_word();
        assert_eq!(editor.text(), "world");
        editor.end();
        editor.insert("\nsecond");
        editor.up();
        assert_eq!(editor.cursor(), 5);
        editor.down();
        assert_eq!(editor.cursor(), 11, "column is kept across lines");
        editor.end();
        editor.delete_to_line_start();
        assert_eq!(editor.text(), "world\n");
        editor.backspace();
        assert_eq!(editor.text(), "world");
    }

    #[test]
    fn history_round_trips_the_draft() {
        let mut editor = Editor::default();
        editor.remember("first");
        editor.remember("second");
        editor.insert("draft");
        editor.history_prev();
        assert_eq!(editor.text(), "second");
        editor.history_prev();
        assert_eq!(editor.text(), "first");
        editor.history_next();
        assert_eq!(editor.text(), "second");
        editor.history_next();
        assert_eq!(editor.text(), "draft");
    }

    #[test]
    fn tokens_and_layout() {
        let mut editor = Editor::default();
        editor.insert("read @src/ma");
        assert_eq!(editor.current_token(), (5, "@src/ma".to_string()));
        editor.replace_token("@src/main.rs ");
        assert_eq!(editor.text(), "read @src/main.rs ");

        let mut editor = Editor::default();
        editor.insert("abcdef\ngh");
        let (lines, cursor) = editor.layout(4);
        assert_eq!(lines, vec!["abcd", "ef", "gh"]);
        assert_eq!(cursor, (2, 2));
        editor.set("abcd");
        let (lines, cursor) = editor.layout(4);
        assert_eq!(lines, vec!["abcd", ""]);
        assert_eq!(cursor, (1, 0));
    }
}
