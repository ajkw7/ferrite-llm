/// Text generated for one request, assembled from raw token bytes.
///
/// Text is released only once it is final: an incomplete UTF-8 character waits for its remaining
/// bytes, and text that may be the start of a stop sequence waits until that is decided.
#[derive(Debug, Default)]
pub struct OutputText {
    pending_bytes: Vec<u8>,
    held_text: String,
}

impl OutputText {
    /// Add the bytes of one token. Returns the text that became final and whether a stop
    /// sequence was found; the stop sequence and anything after it are dropped.
    pub fn push(&mut self, bytes: &[u8], stops: &[String]) -> (String, bool) {
        self.pending_bytes.extend_from_slice(bytes);
        self.decode_complete_chars();

        let found = stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| self.held_text.find(s.as_str()))
            .min();
        if let Some(at) = found {
            self.held_text.truncate(at);
            self.pending_bytes.clear();
            return (std::mem::take(&mut self.held_text), true);
        }

        let hold_from = self
            .held_text
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| stops.iter().any(|s| s.starts_with(&self.held_text[i..])))
            .unwrap_or(self.held_text.len());
        let rest = self.held_text.split_off(hold_from);
        (std::mem::replace(&mut self.held_text, rest), false)
    }

    /// Release everything still held, at the end of generation.
    pub fn finish(&mut self) -> String {
        let mut out = std::mem::take(&mut self.held_text);
        out.push_str(&String::from_utf8_lossy(&std::mem::take(
            &mut self.pending_bytes,
        )));
        out
    }

    fn decode_complete_chars(&mut self) {
        let bytes = std::mem::take(&mut self.pending_bytes);
        let mut chunks = bytes.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            self.held_text.push_str(chunk.valid());
            let invalid = chunk.invalid();
            // A trailing prefix of a valid character may still be completed by the next token.
            let incomplete = chunks.peek().is_none()
                && std::str::from_utf8(invalid).is_err_and(|e| e.error_len().is_none());
            if incomplete {
                self.pending_bytes = invalid.to_vec();
            } else if !invalid.is_empty() {
                self.held_text.push(char::REPLACEMENT_CHARACTER);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(pieces: &[&[u8]], stops: &[&str]) -> (Vec<String>, bool) {
        let stops: Vec<String> = stops.iter().map(|s| (*s).to_string()).collect();
        let mut out = OutputText::default();
        let mut texts = Vec::new();
        for p in pieces {
            let (text, stopped) = out.push(p, &stops);
            texts.push(text);
            if stopped {
                return (texts, true);
            }
        }
        texts.push(out.finish());
        (texts, false)
    }

    #[test]
    fn holds_incomplete_utf8() {
        let (texts, _) = run(&[b"a\xF0\x9F", b"\x99", b"\x82b"], &[]);
        assert_eq!(texts, ["a", "", "\u{1F642}b", ""]);
        // Invalid bytes are replaced at once, a truncated character at the end.
        let (texts, _) = run(&[b"\xFFa\xC3"], &[]);
        assert_eq!(texts, ["\u{FFFD}a", "\u{FFFD}"]);
    }

    #[test]
    fn trims_stop_text_split_across_or_inside_tokens() {
        let (texts, stopped) = run(&[b"hi E", b"N", b"D!"], &["END"]);
        assert!(stopped);
        assert_eq!(texts, ["hi ", "", ""]);
        assert_eq!(run(&[b"one\ntwo"], &["\n"]).0, ["one"]);
        // The earliest match wins, and a false start is released.
        assert_eq!(run(&[b"a--b||"], &["||", "--"]).0, ["a"]);
        assert_eq!(run(&[b"E", b"X", b"EN"], &["END"]).0, ["", "EX", "", "EN"]);
    }
}
