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
/// Whole-chunk cap in CHARS. 2000 chars ≈ 510 tokens at our measured
/// ~3.9 chars/token — inside the 512-token attention sweet spot. Attention
/// is O(S²), so a 4000-char chunk (≈1030 tokens) costs ~4× more per chunk
/// than a 2000-char one for the same text. Measured on the probe corpus:
/// cutting to 2000 keeps recall while roughly halving attention work.
/// Pieces are split on line boundaries so a cap never cuts a line.
pub const CHUNK_MAX_CHARS: usize = 2000;

/// Probe-harness ablation surface (spec §10): the chunk cap is a config
/// value, and sweeping it must not require a rebuild. Invalid values fall
/// back to the constant rather than silently disabling the cap.
fn chunk_max_chars() -> usize {
    std::env::var("EGR_CHUNK_MAX_CHARS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| (500..=20_000).contains(n))
        .unwrap_or(CHUNK_MAX_CHARS)
}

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
    let cap = chunk_max_chars();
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
        let mut body_chars = 0usize;
        let mut last_real = 0usize;
        let mut actual_end = start;
        for i in start..=end {
            let p = pieces[i];
            let p_chars = p.chars().count();
            // §9.8: hard whole-chunk cap. Flush before overflow; the piece
            // that did not fit starts the next chunk (pieces are ≤2000
            // chars, so at least one always fits).
            if !body.is_empty() && body_chars + p_chars + 1 > cap {
                break;
            }
            body.push_str(p);
            body_chars += p_chars + 1;
            // Record the end of the real content BEFORE the separator: the
            // later `truncate(last_real)` drops trailing blank lines, and a
            // piece at exactly the cap must not keep its trailing newline
            // (that would make the chunk cap+1 chars).
            if !p.trim().is_empty() {
                last_real = body.len();
            }
            body.push('\n');
            actual_end = i;
        }
        body.truncate(last_real);
        // N3: drop whitespace-only chunks entirely
        if !body.trim().is_empty() {
            out.push(TextChunk {
                start_line: (start + 1) as u32,
                end_line: (actual_end + 1) as u32,
                text: body,
            });
        }
        start = actual_end + 1;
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

    /// §9.8 regression: a 12 KB single-line bundle must become several
    /// chunks, each under the whole-chunk cap, with essentially all text
    /// retained — previously it was ONE chunk and the tail was silently
    /// dropped by the tokenizer's 2048-token truncation.
    #[test]
    fn whole_chunk_cap_keeps_tail_content() {
        let src = "function f(){return 1}".repeat(600); // 12,000 chars, 1 line
        let chunks = chunk(&src);
        let cap = chunk_max_chars();
        assert!(chunks.len() >= 3, "expected several chunks, got {}", chunks.len());
        for c in &chunks {
            assert!(
                c.text.chars().count() <= cap,
                "chunk of {} chars exceeds cap {cap}",
                c.text.chars().count()
            );
        }
        let covered: usize = chunks.iter().map(|c| c.text.chars().count()).sum();
        assert!(covered as f64 >= src.chars().count() as f64 * 0.99, "covered {covered}");
        // every chunk maps to the single physical line's pseudo-pieces
        // (pseudo-line numbers are the split piece index — §4 known gap)
        assert!(chunks.iter().all(|c| c.start_line >= 1 && c.end_line >= c.start_line));
    }
}
