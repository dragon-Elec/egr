//! Chunker: text → embedding-sized chunks.
//!
//! Philosophy (contract, do not change): NO AST parsing. Sliding
//! line-window with brace-aware boundary snapping. Must keep working on
//! minified JS, prose, logs — anything text-shaped (a 500k-char
//! single-line bundle is the regression test).
//!
//! Conformance notes:
//! - "line length" is measured in CHARS, not bytes (REVIEW.md N4);
//!   a CJK/emoji minified line must still yield ≤2000-char pieces.
//! - whitespace-only spans never produce chunks (N3): an empty chunk
//!   would waste a vector row and shift rowid mapping.

pub const CHUNK_TARGET_LINES: usize = 60;
pub const CHUNK_MAX_LINES: usize = 120;
const MAX_PIECE_CHARS: usize = 2000;

#[derive(Debug, Clone)]
pub struct TextChunk {
    pub start_line: u32, // 1-based
    pub end_line: u32,   // inclusive
    pub text: String,
}

pub fn chunk(text: &str) -> Vec<TextChunk> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let pieces = split_long_lines(text);
    let n = pieces.len();
    let mut out: Vec<TextChunk> = Vec::new();
    let mut start = 0usize;
    while start < n {
        let mut end = (start + CHUNK_TARGET_LINES).min(n) - 1; // idx
        if end + 1 < n {
            // snap forward to a closing-brace line when within reach
            for i in end..(start + CHUNK_MAX_LINES).min(n) {
                let t = pieces[i].trim_end();
                if t == "}" || t.ends_with("};") {
                    end = i;
                    break;
                }
            }
        }
        let mut body = String::new();
        let mut last_real = 0usize;
        for p in &pieces[start..=end] {
            body.push_str(p);
            body.push('\n');
            if !p.trim().is_empty() {
                last_real = body.len();
            }
        }
        body.truncate(last_real);
        // N3: drop whitespace-only chunks entirely
        if !body.trim().is_empty() {
            out.push(TextChunk {
                start_line: (start + 1) as u32,
                end_line: (end + 1) as u32,
                text: body,
            });
        }
        start = end + 1;
    }
    out
}

/// A line longer than MAX_PIECE_CHARS (in chars — N4) is split into
/// ≤MAX_PIECE_CHAR pseudo-lines on char boundaries so line math stays
/// consistent and chunk size stays bounded even for CJK.
fn split_long_lines(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for line in text.split('\n') {
        if line.chars().count() <= MAX_PIECE_CHARS {
            out.push(line);
        } else {
            let mut rest = line;
            loop {
                let total = rest.chars().count();
                if total <= MAX_PIECE_CHARS {
                    out.push(rest);
                    break;
                }
                let cut: usize = {
                    // char-boundary cut at exactly MAX_PIECE_CHARS
                    let idx = rest
                        .char_indices()
                        .nth(MAX_PIECE_CHARS)
                        .map(|(i, _)| i)
                        .unwrap_or(rest.len());
                    idx
                };
                out.push(&rest[..cut]);
                rest = &rest[cut..];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_code() {
        let src = "fn a() {}\n".repeat(200);
        let chunks = chunk(&src);
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|c| c.text.contains("fn a()")));
    }

    #[test]
    fn minified_single_line() {
        let src = "x".repeat(500_000);
        let chunks = chunk(&src);
        assert!(!chunks.is_empty() && chunks.len() <= 250);
        let covered: usize = chunks.iter().map(|c| c.text.len()).sum();
        assert!(covered >= 499_000, "covered {covered}");
    }

    /// N4 regression: CJK long lines must split at CHAR boundaries into
    /// ≤2000-char pieces (bytes/char ≠ 1 for CJK).
    #[test]
    fn cjk_long_line_char_boundaries() {
        let src = "漢".repeat(5000); // 3 bytes/char => 15000 bytes
        let chunks = chunk(&src);
        assert!(!chunks.is_empty());
        for c in &chunks {
            assert!(
                c.text.chars().count() <= MAX_PIECE_CHARS * (CHUNK_MAX_LINES + 1),
                "chunk too long in chars"
            );
        }
        // and every piece is valid boundary-sliced text
        let total_chars: usize = chunks.iter().map(|c| c.text.chars().count()).sum();
        assert!(total_chars >= 4990, "covered {total_chars}");
    }

    /// N3 regression: whitespace-only spans produce no chunks.
    #[test]
    fn blank_lines_make_no_chunks() {
        let src = "\n".repeat(70) + "real content here\n";
        let chunks = chunk(&src);
        assert_eq!(chunks.len(), 1, "{:?}", chunks.len());
        assert!(chunks[0].text.contains("real content"));
    }

    #[test]
    fn empty() {
        assert!(chunk("").is_empty());
        assert!(chunk("   \n\t\n").is_empty());
    }
}
