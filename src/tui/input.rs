//! The prompt line: text, a cursor and a history of submitted lines.

/// Submitted lines kept for recall with Up/Down.
const HISTORY_LIMIT: usize = 200;

#[derive(Debug, Default)]
pub struct InputLine {
    text: String,
    /// Byte offset into `text`, always on a char boundary.
    cursor: usize,
    history: Vec<String>,
    /// Position while browsing history; `None` when editing a new line.
    browsing: Option<usize>,
    /// The line being typed before history browsing started.
    draft: String,
}

impl InputLine {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn set(&mut self, text: impl Into<String>) {
        self.text = text.into();
        self.cursor = self.text.len();
        self.browsing = None;
    }

    pub fn insert_char(&mut self, c: char) {
        self.text.insert(self.cursor, c);
        self.cursor += c.len_utf8();
    }

    /// Insert pasted text. Line breaks are kept, other control characters dropped, so a
    /// paste never submits or triggers shortcuts.
    pub fn insert_str(&mut self, s: &str) {
        let clean: String = s
            .replace("\r\n", "\n")
            .chars()
            .map(|c| if c == '\r' { '\n' } else if c == '\t' { ' ' } else { c })
            .filter(|c| *c == '\n' || !c.is_control())
            .collect();
        self.text.insert_str(self.cursor, &clean);
        self.cursor += clean.len();
    }

    fn prev_boundary(&self) -> usize {
        self.text[..self.cursor].char_indices().next_back().map(|(i, _)| i).unwrap_or(0)
    }

    fn next_boundary(&self) -> usize {
        self.text[self.cursor..].chars().next().map(|c| self.cursor + c.len_utf8()).unwrap_or(self.text.len())
    }

    /// Start of the word left of the cursor (skips spaces, then non-spaces).
    fn word_start(&self) -> usize {
        let left = &self.text[..self.cursor];
        let trimmed = left.trim_end_matches(char::is_whitespace);
        trimmed.char_indices().rev().find(|(_, c)| c.is_whitespace()).map(|(i, c)| i + c.len_utf8()).unwrap_or(0)
    }

    pub fn backspace(&mut self) {
        let start = self.prev_boundary();
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }

    pub fn delete(&mut self) {
        let end = self.next_boundary();
        self.text.replace_range(self.cursor..end, "");
    }

    pub fn delete_word_left(&mut self) {
        let start = self.word_start();
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
    }

    pub fn delete_to_start(&mut self) {
        self.text.replace_range(..self.cursor, "");
        self.cursor = 0;
    }

    pub fn delete_to_end(&mut self) {
        self.text.truncate(self.cursor);
    }

    pub fn left(&mut self) {
        self.cursor = self.prev_boundary();
    }

    pub fn right(&mut self) {
        self.cursor = self.next_boundary();
    }

    pub fn home(&mut self) {
        self.cursor = 0;
    }

    pub fn end(&mut self) {
        self.cursor = self.text.len();
    }

    /// Take the line for submission and remember it in the history.
    pub fn take(&mut self) -> String {
        let line = std::mem::take(&mut self.text);
        self.cursor = 0;
        self.browsing = None;
        self.draft.clear();
        if !line.trim().is_empty() && self.history.last() != Some(&line) {
            self.history.push(line.clone());
            if self.history.len() > HISTORY_LIMIT {
                self.history.remove(0);
            }
        }
        line
    }

    pub fn history_prev(&mut self) {
        let next = match self.browsing {
            None if self.history.is_empty() => return,
            None => {
                self.draft = self.text.clone();
                self.history.len() - 1
            }
            Some(0) => return,
            Some(i) => i - 1,
        };
        self.browsing = Some(next);
        self.text = self.history[next].clone();
        self.cursor = self.text.len();
    }

    pub fn history_next(&mut self) {
        let Some(i) = self.browsing else { return };
        if i + 1 < self.history.len() {
            self.browsing = Some(i + 1);
            self.text = self.history[i + 1].clone();
        } else {
            self.browsing = None;
            self.text = std::mem::take(&mut self.draft);
        }
        self.cursor = self.text.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editing_respects_multibyte_characters() {
        let mut line = InputLine::default();
        for c in "aşı🚀".chars() {
            line.insert_char(c);
        }
        line.left();
        line.left();
        line.insert_char('x');
        assert_eq!(line.text(), "aşxı🚀");
        line.backspace();
        line.delete();
        assert_eq!(line.text(), "aş🚀");
        line.home();
        line.left();
        line.backspace();
        line.end();
        line.right();
        line.delete();
        assert_eq!(line.text(), "aş🚀");
        line.delete_to_start();
        assert!(line.is_empty());
    }

    #[test]
    fn word_and_line_kills() {
        let mut line = InputLine::default();
        line.set("hello brave  world  ");
        line.delete_word_left();
        assert_eq!(line.text(), "hello brave  ");
        line.delete_word_left();
        assert_eq!(line.text(), "hello ");
        line.home();
        line.right();
        line.delete_to_end();
        assert_eq!(line.text(), "h");
    }

    #[test]
    fn paste_keeps_line_breaks_and_drops_control_characters() {
        let mut line = InputLine::default();
        line.set("ab");
        line.left();
        line.insert_str("1\r\n2\r3\t4\u{1b}[31m\u{7}");
        assert_eq!(line.text(), "a1\n2\n3 4[31mb");
        assert_eq!(line.cursor(), line.text().len() - 1);
    }

    #[test]
    fn history_recall_keeps_the_draft() {
        let mut line = InputLine::default();
        line.set("first");
        assert_eq!(line.take(), "first");
        line.set("second");
        line.take();
        line.set("second");
        line.take();
        line.set("dra");
        line.history_prev();
        assert_eq!(line.text(), "second");
        line.history_prev();
        assert_eq!(line.text(), "first", "repeated lines are stored once");
        line.history_prev();
        assert_eq!(line.text(), "first");
        line.history_next();
        line.history_next();
        assert_eq!(line.text(), "dra");
        line.history_next();
        assert_eq!(line.text(), "dra");
    }
}
