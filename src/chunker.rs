//! Chunker: text → embedding-sized chunks.
//!
//! v1 philosophy (decided 2026-11-09): NO AST parsing. Sliding line-window
//! with brace-aware boundary snapping. Works on minified JS, prose, logs,
//! anything text-shaped — exactly where tree-sitter chunkers fail.
//! (binCli-DZ7969Df.mjs is the regression test: must not crash, must
//! produce sane chunks from a 300k-char single line.)

pub const CHUNK_TARGET_LINES: usize = 60;
pub const CHUNK_MAX_LINES: usize = 120;

#[derive(Debug, Clone)]
pub struct TextChunk {
    pub start_line: u32, // 1-based
    pub end_line: u32,   // inclusive
    pub text: String,
}

/// Chunk by lines: accumulate until >= target lines, then try to close at a
/// brace-dedent boundary within the next CHUNK_MAX_LINES lines. Long single
/// lines (minified) get hard-split by characters into pseudo-line pieces so
/// the line math stays consistent.
pub fn chunk(text: &str) -> Vec<TextChunk> {
    let pieces = split_long_lines(text);
    let n = pieces.len();
    if text.trim().is_empty() || n == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < n {
        let mut end = (start + CHUNK_TARGET_LINES).min(n) - 1; // idx
        if end + 1 < n {
            // try to snap forward to a closing-brace line for coherence
            let mut snapped = end;
            for i in end..(start + CHUNK_MAX_LINES).min(n) {
                let t = pieces[i].trim();
                if t == "}" || t == "});" || t == "}" || t.ends_with("};") {
                    snapped = i;
                    break;
                }
            }
            end = snapped;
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
        out.push(TextChunk {
            start_line: (start + 1) as u32,
            end_line: (end + 1) as u32,
            text: body,
        });
        start = end + 1;
    }
    out
}

/// A "line" longer than ~2000 chars (minified bundle) is split into
/// 2000-char pseudo-lines so chunks stay embedding-sized.
fn split_long_lines(text: &str) -> Vec<&str> {
    const MAX: usize = 2000;
    let mut out = Vec::new();
    for line in text.split('\n') {
        if line.len() <= MAX {
            out.push(line);
        } else {
            let mut rest = line;
            while rest.len() > MAX {
                // don't split mid-utf8
                let mut cut = MAX;
                while !rest.is_char_boundary(cut) {
                    cut -= 1;
                }
                out.push(&rest[..cut]);
                rest = &rest[cut..];
            }
            out.push(rest);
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
        let src = "x".repeat(500_000); // one giant line
        let chunks = chunk(&src);
        // 500k chars / 2000-char pseudo-lines = 250 pieces; ~60/chunk => ~5 chunks
        assert!(!chunks.is_empty() && chunks.len() <= 250);
        // every chunk must be bounded, and together they cover everything
        let covered: usize = chunks.iter().map(|c| c.text.len()).sum();
        assert!(covered >= 499_000, "covered {covered}");
        assert!(chunks.iter().all(|c| c.text.len() <= 2000 * 121 + 8));
    }

    #[test]
    fn empty() {
        assert!(chunk("").is_empty());
    }
}
