//! Match snippets: the one-line `match` object a hit carries at
//! `--detail snippet`.
//!
//! Split out of `search.rs` at the seam "text -> MatchSnippet" (pure move):
//! the vector scan and RRF fusion have nothing to do with turning a chunk
//! body into a quotable line, and `quick`'s renderer needs the constructors
//! without the index. `crate::search::{MatchSnippet, lexical_snippet,
//! preview_snippet}` re-exports every item here, so no caller changed.
//!
//! Whole-file unit tests live here for the same reason: they exercise the
//! constructors, not the index.

/// A single match preview for `--detail snippet`.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchSnippet {
    /// ABSOLUTE line number in the file (chunk start + offset within chunk).
    pub line: u32,
    /// Single line, hard-capped 160 chars, `…` elision when trimmed.
    pub text: String,
    /// false = the text centres on a real query-term occurrence (a locator).
    /// true = vector-only hit: the text is a preview (first non-blank line),
    /// NOT a locator for the matched semantics.
    pub synthetic: bool,
}

const SNIPPET_MAX: usize = 160;

/// Case-insensitive substring search that returns a BYTE offset valid in
/// `hay`. Char-wise so Unicode case expansion cannot desync offsets.
fn find_ci(hay: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() {
        return None;
    }
    let nc: Vec<char> = needle.chars().flat_map(|c| c.to_lowercase()).collect();
    if nc.is_empty() {
        return None;
    }
    for (start, _) in hay.char_indices() {
        let mut it = hay[start..].chars().flat_map(|c| c.to_lowercase());
        if it.by_ref().take(nc.len()).eq(nc.iter().copied()) {
            return Some(start);
        }
    }
    None
}

/// Term-centred snippet for a lexical hit: find the first case-insensitive
/// occurrence of any query token in the body, take ~160 chars around it,
/// elide with `…`. `line` is the absolute line of the centred line.
/// FTS5's `snippet()` is not available on this read path (body comes from the
/// FTS table but we need our own window + absolute line math anyway).
pub fn lexical_snippet(body: &str, start_line: u32, tokens: &[String]) -> MatchSnippet {
    // Case-insensitive first occurrence of any token (earliest offset wins;
    // at the same offset the longer token). Byte-safe: comparison is per
    // char, because `str::to_lowercase` can change byte lengths and would
    // corrupt offsets computed against the lowercased copy.
    let mut tokens_sorted: Vec<&String> = tokens.iter().collect();
    tokens_sorted.sort_by_key(|t| std::cmp::Reverse(t.len()));
    let mut best: Option<(usize, usize)> = None; // (byte offset, token len)
    for t in tokens_sorted {
        if t.is_empty() {
            continue;
        }
        if let Some(pos) = find_ci(body, t) {
            match best {
                Some((p, l)) if p < pos || (p == pos && l >= t.len()) => {}
                _ => best = Some((pos, t.len())),
            }
        }
    }
    match best {
        Some((pos, _len)) => {
            // Centre a window on the match.
            let window = SNIPPET_MAX.saturating_sub(1); // room for one ellipsis
            let half = window / 2;
            let start = pos.saturating_sub(half);
            // Clamp start to a char boundary.
            let mut start = start;
            while start > 0 && !body.is_char_boundary(start) {
                start -= 1;
            }
            let mut end = (start + window).min(body.len());
            while end < body.len() && !body.is_char_boundary(end) {
                end += 1;
            }
            let mut text: String = body[start..end]
                .chars()
                .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
                .collect();
            let lead = start > 0;
            let trail = end < body.len();
            if lead {
                text.insert(0, '…');
            }
            if trail {
                text.push('…');
            }
            // Absolute line number of the centred line.
            let line_no = body[..pos].matches('\n').count() as u32 + start_line;
            MatchSnippet {
                line: line_no,
                text,
                synthetic: false,
            }
        }
        None => {
            // Lexical hit whose body does not literally contain a query token
            // (porter stems differ from surface tokens). Fall back to the
            // vector-only preview shape and mark it synthetic.
            preview_snippet(body, start_line)
        }
    }
}

/// Preview snippet for a vector-only hit: first non-blank body line, hard
/// cap 160 chars. `synthetic: true` — this is a preview, not a locator.
pub fn preview_snippet(body: &str, start_line: u32) -> MatchSnippet {
    let raw = body.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let mut text: String = raw.chars().take(SNIPPET_MAX).collect();
    if raw.chars().count() > SNIPPET_MAX {
        text.push('…');
    }
    MatchSnippet {
        line: start_line,
        text,
        synthetic: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lexical hit: snippet centres on the query term, ≤160 chars, synthetic=false.
    #[test]
    fn snippet_centres_on_lexical_term() {
        // Term at offset ~500.
        let mut body = String::from("start ");
        while body.len() < 500 {
            body.push_str("filler ");
        }
        body.push_str("execution provider lives here");
        let s = lexical_snippet(&body, 41, &["provider".to_string()]);
        assert!(
            !s.synthetic,
            "term-centred snippet is a locator, not a preview"
        );
        assert!(s.text.contains("provider"), "snippet: {:?}", s.text);
        assert!(
            s.text.chars().count() <= 160,
            "len: {}",
            s.text.chars().count()
        );
        // The matched line is within the chunk; here everything is one line.
        assert_eq!(s.line, 41);
    }

    /// Vector-only hit: no query term present → first non-blank line,
    /// synthetic=true, hard cap 160.
    #[test]
    fn snippet_vector_only_is_marked_synthetic() {
        let body = "\n\n   \nlet semantic = match_here(); // first non-blank\nmore";
        let s = preview_snippet(body, 10);
        assert!(s.synthetic);
        assert_eq!(s.text, "let semantic = match_here(); // first non-blank");
        assert_eq!(s.line, 10);
        // Long line is hard-capped at 160 chars with ellipsis.
        let long = "x".repeat(300);
        let s2 = preview_snippet(&long, 1);
        assert_eq!(s2.text.chars().count(), 161); // 160 + '…'
        assert!(s2.text.ends_with('…'));
        // Lexical path with stemmed-away token also degrades to synthetic.
        let s3 = lexical_snippet("nothing here matches", 7, &["zzz".to_string()]);
        assert!(s3.synthetic);
    }

    /// match.line must be ABSOLUTE in the file, not an offset in the chunk.
    #[test]
    fn snippet_line_is_absolute() {
        // Chunk starts at line 41; the term sits on its 3rd line.
        let body = "line one\nline two\nneedle here\nline four";
        let s = lexical_snippet(body, 41, &["needle".to_string()]);
        assert_eq!(s.line, 43, "41 + offset 2 = 43");
        assert!(s.text.contains("needle"));
        assert!(!s.synthetic);
    }
}
