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
//! - consecutive chunks may overlap by n lines (default 0 = off, exact
//!   pre-overlap behaviour) so a phrase cut by a chunk boundary is
//!   matchable in one of the two chunks — see CHUNK_OVERLAP_LINES.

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
///
/// `pub(crate)` because the §9.8 token preflight must reason about the cap
/// the chunker will ACTUALLY use, not the raw argv — a second parse of
/// `EGR_CHUNK_MAX_CHARS` at the call site would be a second definition of
/// the same knob, free to drift.
pub(crate) fn chunk_max_chars() -> usize {
    std::env::var("EGR_CHUNK_MAX_CHARS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| (500..=20_000).contains(n))
        .unwrap_or(CHUNK_MAX_CHARS)
}

/// Chunk overlap in LINES between consecutive chunks. Default 0 — i.e.
/// today's exact behaviour: a chunk's hash is a cache key and its bytes are
/// vector-file content, so existing indexes must stay byte-identical unless
/// overlap is explicitly requested. Any nonzero value changes chunk
/// boundaries; since 0.8.0 the value rides in the ceremony digest
/// (see `ceremony::document_digest`), so the next `index` re-chunks —
/// --force is no longer needed to make that happen.
pub const CHUNK_OVERLAP_LINES: usize = 0;

/// Why overlap exists: without it, a query phrase that straddles a chunk
/// boundary is invisible to BOTH chunks — chunk N ends mid-phrase and
/// chunk N+1 begins mid-phrase, so neither contains the whole thing and
/// the phrase is unmatchable. Carrying the last n lines of chunk N into
/// the head of chunk N+1 puts the full phrase inside one of the two.
/// Same ablation surface as `chunk_max_chars()` (spec §10): read from
/// `EGR_CHUNK_OVERLAP_LINES`, and invalid values fall back to the constant
/// rather than silently disabling the knob.
fn chunk_overlap_lines() -> usize {
    std::env::var("EGR_CHUNK_OVERLAP_LINES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| (0..=20).contains(n))
        .unwrap_or(CHUNK_OVERLAP_LINES)
}

#[derive(Debug, Clone, PartialEq)]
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
    let overlap = chunk_overlap_lines();
    let n = pieces.len();
    let mut out: Vec<TextChunk> = Vec::new();
    let mut start = 0usize;
    // (first, last) piece idx of the previously EMITTED chunk, consulted
    // only when overlap > 0. `None` for the first chunk (nothing precedes
    // it to copy from), after a chunk whose remaining tail lines all fit
    // inside the overlap budget (a follow-up built purely of copies must
    // not exist), and after an N3-dropped chunk (copying across the gap
    // a dropped chunk left would duplicate text that was never emitted
    // adjacently).
    let mut prev: Option<(usize, usize)> = None;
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
        // Overlap head: copy up to `overlap` tail lines of the previous
        // chunk into the start of this one. Without this, a query phrase
        // that straddles the chunk boundary is invisible to BOTH chunks —
        // chunk N ends mid-phrase, chunk N+1 begins mid-phrase, and neither
        // embeds the whole thing. That boundary-straddle hole is the whole
        // reason this knob exists.
        let mut fe = start; // first piece this chunk contains (idx)
        if overlap > 0 {
            if let Some((pf, pe)) = prev {
                // Only the immediately preceding chunk supplies copies:
                // pe+1 == start means adjacency survived cap flushes and
                // N3 drops. Copying from anything earlier would re-embed
                // lines that belong to a non-adjacent chunk.
                if pe + 1 == start {
                    let prev_len = pe + 1 - pf;
                    // min(overlap, own-1): with overlap >= a chunk's own
                    // line count (tiny files), copying the previous chunk
                    // wholesale would stall progress forever — this chunk
                    // must always keep at least one line of its own. The
                    // prev_len clamp keeps the copy window inside the
                    // previous chunk's actual lines.
                    let own = end + 1 - start;
                    let fixed = overlap.min(own.saturating_sub(1)).min(prev_len);
                    if fixed > 0 {
                        // Blank lines are dropped from the overlap set: they
                        // bridge no phrase and only pad the copy. Blanks
                        // that sit BETWEEN chosen non-blank lines ride
                        // along unchanged so the chunk text stays an exact
                        // span of the file.
                        let lo = pe + 1 - fixed;
                        let mut sel: Option<usize> = None;
                        let mut cnt = 0usize;
                        let mut i = pe + 1;
                        while i > lo && cnt < fixed {
                            i -= 1;
                            if !pieces[i].trim().is_empty() {
                                sel = Some(i);
                                cnt += 1;
                            }
                        }
                        if let Some(s) = sel {
                            fe = s;
                            // Whole-chunk cap: drop copied lines from the
                            // FRONT until at least the first own line fits.
                            // Dropping a copy costs nothing (it is still
                            // fully embedded in chunk N); dropping an own
                            // line would lose content. With zero copies
                            // left the pre-existing per-piece cap logic
                            // bounds the rest.
                            let ov_chars = |f: usize| {
                                pieces[f..start]
                                    .iter()
                                    .map(|p| p.chars().count() + 1)
                                    .sum::<usize>()
                            };
                            let first_own = pieces[start].chars().count() + 1;
                            while fe < start && ov_chars(fe) + first_own > cap {
                                fe += 1;
                            }
                        }
                    }
                }
            }
        }
        let mut body = String::new();
        let mut body_chars = 0usize;
        let mut last_real = 0usize;
        let mut actual_end = fe;
        for i in fe..=end {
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
                // Line accounting is authoritative: with overlap, start_line
                // is the real 1-based number of the chunk's actual first
                // copied line (never earlier), so a reader given
                // (path, start_line, end_line) can `sed -n '<s>,<e>p'` the
                // file and see the chunk's lines in order.
                start_line: (fe + 1) as u32,
                end_line: (actual_end + 1) as u32,
                text: body,
            });
            // Tail clamp: let the next chunk copy from this one only when
            // more than `overlap` lines remain after it — otherwise every
            // line the next chunk would own is already a copy and a chunk
            // made only of duplicates must not be emitted (N3's vector-row
            // waste, one level up).
            prev = if n > actual_end + overlap + 1 {
                Some((fe, actual_end))
            } else {
                None
            };
        } else {
            prev = None;
        }
        start = actual_end + 1; // always advances by >= 1 line: no loop risk
    }
    out
}

/// A line longer than MAX_PIECE_CHARS (in chars — N4) is split into
/// ≤MAX_PIECE_CHAR pseudo-lines on char boundaries so line math stays
/// consistent and chunk size stays bounded even for CJK.
///
/// O(n), not O(n²): the old loop ran `rest.chars().count()` at the top of every
/// iteration to decide whether to stop, which rescans the whole remainder —
/// on the 500k-char single-line bundle that is ~250 iterations of up to 500k
/// chars. `remaining` is the char count of the un-cut suffix, decremented by
/// exactly what each cut consumed, so the same decision is made without the
/// scan. The cut POSITIONS are byte-for-byte what they were: the stop condition
/// (`remaining <= MAX_PIECE_CHARS`) is the same predicate on the same number,
/// and the cut is still "the byte index of the MAX_PIECE_CHARS-th char". They
/// must not move — `document_digest` and every stored chunk depend on them.
fn split_long_lines(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for line in text.split('\n') {
        // `char_indices().nth(k)` yields at most k+1 items, so this count is
        // bounded by the line length and happens ONCE per line.
        let mut remaining = line.chars().count();
        if remaining <= MAX_PIECE_CHARS {
            out.push(line);
            continue;
        }
        let mut rest = line;
        loop {
            if remaining <= MAX_PIECE_CHARS {
                out.push(rest);
                break;
            }
            // char-boundary cut at exactly MAX_PIECE_CHARS. `nth` on a slice
            // known to hold more than MAX_PIECE_CHARS chars always yields.
            let idx = rest
                .char_indices()
                .nth(MAX_PIECE_CHARS)
                .map(|(i, _)| i)
                .unwrap_or(rest.len());
            out.push(&rest[..idx]);
            // Count the PREFIX, not a assumed MAX_PIECE_CHARS: the prefix is at
            // most MAX_PIECE_CHARS chars, so this scan is bounded per cut, and
            // summing over the cuts of one line is O(line) rather than O(line²).
            remaining -= rest[..idx].chars().count();
            rest = &rest[idx..];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Overlap tests change chunk boundaries, and the boundary logic reads
    /// TWO process-global env vars (EGR_CHUNK_OVERLAP_LINES + the cap's
    /// EGR_CHUNK_MAX_CHARS). Rust runs #[test]s in one process with N
    /// threads, so a test that sets one while another reads it is a race
    /// — cfg tests read EGR_CHUNK_MAX_CHARS too (config::Config::load).
    /// A static mutex serializes every test that touches those vars, and
    /// the RAII guard restores the previous value on the way out so a
    /// poisoned/panicking test cannot leak its setting into the next one.
    struct EnvGuard {
        saved: Vec<(&'static str, Option<String>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    impl EnvGuard {
        /// Several vars at once under ONE lock: two separate `set` calls would
        /// deadlock on the already-held, non-reentrant ENV_LOCK.
        fn set(pairs: &[(&'static str, Option<&str>)]) -> Self {
            let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let mut saved = Vec::with_capacity(pairs.len());
            // SAFETY: ENV_LOCK is held for the whole guard lifetime, so no
            // other test touches these vars concurrently; the non-test
            // program never runs this code.
            unsafe {
                for (key, val) in pairs {
                    saved.push((*key, std::env::var(key).ok()));
                    match val {
                        Some(v) => std::env::set_var(key, v),
                        None => std::env::remove_var(key),
                    }
                }
            }
            Self { saved, _lock: lock }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            // SAFETY: still holding ENV_LOCK via _lock (dropped after this).
            unsafe {
                for (key, prev) in &self.saved {
                    match prev {
                        Some(v) => std::env::set_var(key, v),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    #[test]
    fn normal_code() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let src = "fn a() {}\n".repeat(200);
        let chunks = chunk(&src);
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|c| c.text.contains("fn a()")));
    }

    #[test]
    fn minified_single_line() {
        // reads EGR_CHUNK_MAX_CHARS via chunk_max_chars(): hold ENV_LOCK so a
        // concurrent overlap test's env mutation cannot change the cap here.
        let _lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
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
        let _lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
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
        let _lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let src = "\n".repeat(70) + "real content here\n";
        let chunks = chunk(&src);
        assert_eq!(chunks.len(), 1, "{:?}", chunks.len());
        assert!(chunks[0].text.contains("real content"));
    }

    #[test]
    fn empty() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        assert!(chunk("").is_empty());
        assert!(chunk("   \n\t\n").is_empty());
    }

    /// §9.8 regression: a 12 KB single-line bundle must become several
    /// chunks, each under the whole-chunk cap, with essentially all text
    /// retained — previously it was ONE chunk and the tail was silently
    /// dropped by the tokenizer's 2048-token truncation.
    #[test]
    fn whole_chunk_cap_keeps_tail_content() {
        // This test reads chunk_max_chars() after chunk(); every chunker test
        // that TOUCHES that env var must hold ENV_LOCK so the two never race.
        let _lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let src = "function f(){return 1}".repeat(600); // 12,000 chars, 1 line
        let chunks = chunk(&src);
        let cap = chunk_max_chars();
        assert!(
            chunks.len() >= 3,
            "expected several chunks, got {}",
            chunks.len()
        );
        for c in &chunks {
            assert!(
                c.text.chars().count() <= cap,
                "chunk of {} chars exceeds cap {cap}",
                c.text.chars().count()
            );
        }
        let covered: usize = chunks.iter().map(|c| c.text.chars().count()).sum();
        assert!(
            covered as f64 >= src.chars().count() as f64 * 0.99,
            "covered {covered}"
        );
        // every chunk maps to the single physical line's pseudo-pieces
        // (pseudo-line numbers are the split piece index — §4 known gap)
        assert!(
            chunks
                .iter()
                .all(|c| c.start_line >= 1 && c.end_line >= c.start_line)
        );
    }

    #[test]
    fn overlap_zero_is_byte_identical() {
        // Regression guard for existing indexes: chunk hashes are cache keys
        // and chunk bytes are vector-file content, so overlap 0 must give
        // EXACTLY today's output, not merely an equivalent one.
        assert_eq!(CHUNK_OVERLAP_LINES, 0, "default constant must be 0");
        let env = EnvGuard::set(&[("EGR_CHUNK_OVERLAP_LINES", None)]);
        assert_eq!(chunk_overlap_lines(), 0, "env unset must yield 0");
        let src = (0..200)
            .map(|i| format!("call_{}();", i))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(chunk(&src), chunk(&src)); // determinism (derive PartialEq)
        drop(env);
    }

    #[test]
    fn overlap_repeats_last_lines_and_keeps_line_numbers_real() {
        let _env = EnvGuard::set(&[("EGR_CHUNK_OVERLAP_LINES", Some("2"))]);
        let src = (1..=200)
            .map(|i| format!("L{}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let cs = chunk(&src);
        // Independently derived from the 1-based file lines: chunk 1 is the
        // first 60 lines, so chunk 2 begins by repeating lines 59 and 60.
        assert_eq!(cs[0].end_line, 60);
        let c0_tail: Vec<&str> = cs[0].text.split('\n').rev().take(2).collect();
        assert_eq!(c0_tail, vec!["L60", "L59"], "chunk-0 last two lines");
        let c1 = &cs[1];
        assert_eq!(c1.start_line, 59);
        assert_eq!(c1.end_line, 120, "end advances normally");
        let lines: Vec<&str> = c1.text.split('\n').collect();
        assert_eq!(lines[0], "L59", "first overlap line");
        assert_eq!(lines[1], "L60", "second overlap line");
        assert_eq!(lines.len() as u32, 62, "2 copies + 60 own = 62 lines");
        // sed-equivalence: the chunk text must be exactly the file lines its
        // numbers cite — this is the property a reader's
        // `sed -n '<start>,<end>p'` depends on.
        let file_lines: Vec<&str> = src.split('\n').collect();
        for c in &cs {
            let want = file_lines[(c.start_line - 1) as usize..c.end_line as usize].join("\n");
            assert_eq!(c.text, want, "chunk {}..{}", c.start_line, c.end_line);
        }
    }

    #[test]
    fn overlap_does_not_duplicate_at_file_start() {
        let _env = EnvGuard::set(&[("EGR_CHUNK_OVERLAP_LINES", Some("5"))]);
        let src: String = (1..=200)
            .map(|i| format!("x{}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let cs = chunk(&src);
        assert_eq!(cs[0].start_line, 1, "first chunk starts at line 1");
        assert_eq!(cs[0].text.split('\n').next().unwrap(), "x1");
    }

    #[test]
    fn overlap_never_emits_all_duplicate_tail_chunk() {
        // 61 lines, overlap 2: chunk 1 holds 1..=60; only 1 tail line (61)
        // remains, which is <= 2, so no follow-up of pure copies may exist.
        let _env = EnvGuard::set(&[("EGR_CHUNK_OVERLAP_LINES", Some("2"))]);
        let src: String = (1..=61)
            .map(|i| format!("v{}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let cs = chunk(&src);
        // 61 lines, overlap 2: chunk 1 holds 1..=60, leaving exactly ONE tail
        // line (61). Since 1 <= overlap, the follow-up chunk carries NO copies
        // (an all-duplicate chunk must not exist), but it still exists — with
        // its own line only — because dropping it would lose line 61 from the
        // index entirely. Own line = one non-overlap line = legal.
        assert_eq!(cs.len(), 2, "got {} chunks", cs.len());
        assert_eq!(cs[0].start_line, 1);
        assert_eq!(cs[0].end_line, 60);
        assert_eq!(cs[1].start_line, 61, "no copies: cites only its own line");
        assert_eq!(cs[1].end_line, 61);
        assert_eq!(
            cs[1].text, "v61",
            "chunk 2 is exactly the remaining tail line"
        );
        assert!(cs[0].text.ends_with("v60"));

        // 62 lines: two tail lines remain, still <= overlap, still zero copies
        // — and never a chunk made only of overlap lines.
        let src62: String = (1..=62)
            .map(|i| format!("v{}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let cs62 = chunk(&src62);
        assert_eq!(cs62.len(), 2, "62 lines overlap-2: {} chunks", cs62.len());
        assert_eq!(cs62[1].text, "v61\nv62");
        assert!(
            cs.iter()
                .chain(cs62.iter())
                .all(|c| c.text.split('\n').count() >= 1)
        );
    }

    #[test]
    fn overlap_respects_char_cap() {
        // ~101-char lines with a 1500-char cap: 2 overlap lines (~204 chars)
        // onto a full chunk push it over, so copies must be dropped from
        // the front until at least the first own line fits. Dropping own
        // lines instead is what the "no line lost" assert forbids.
        let _g = EnvGuard::set(&[
            ("EGR_CHUNK_MAX_CHARS", Some("1500")),
            ("EGR_CHUNK_OVERLAP_LINES", Some("2")),
        ]);
        let mut src = String::from("header");
        for i in 0..240 {
            src.push_str(&format!("\n{}_{}", "a".repeat(99), i));
        }
        let cs = chunk(&src);
        assert!(cs.len() >= 2, "need multiple chunks to have overlap at all");
        for (i, c) in cs.iter().enumerate() {
            let chars = c.text.chars().count();
            assert!(chars <= 1500, "chunk {i} is {chars} chars > cap 1500");
        }
        // overlap must never cost content: every raw line survives somewhere
        for i in 0..240 {
            let needle = format!("_{}", i);
            assert!(
                cs.iter().any(|c| c.text.contains(&needle)),
                "line {} lost",
                i
            );
        }
        // and when overlap DID fit, adjacency held: consecutive chunks must
        // really overlap (that is the point of the knob)
        let overlapped = cs.windows(2).any(|w| w[1].start_line <= w[0].end_line);
        assert!(
            overlapped,
            "no overlapping spans found, overlap never engaged"
        );
    }

    #[test]
    fn overlap_terminates_on_tiny_input() {
        // 5 lines with overlap 20: n >= own lines, so the min-clamp must keep
        // progress; without it this input loops forever. A chunker that can
        // hang on a small file would hang every index run — ship-blocker.
        let _env = EnvGuard::set(&[("EGR_CHUNK_OVERLAP_LINES", Some("20"))]);
        let src: String = (1..=5)
            .map(|i| format!("t{}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let cs = chunk(&src); // reaching here at all proves termination
        assert!(!cs.is_empty(), "must produce >= 1 chunk");
        assert!(cs.len() <= 2, "5 lines cannot yield {} chunks", cs.len());
        assert!(cs.iter().all(|c| c.end_line <= 5));
    }

    #[test]
    fn overlap_plus_minified_line_still_works() {
        // The 500k-char single-line bundle regression (contract: must keep
        // working on anything text-shaped) with overlap ON: pseudo-lines
        // from split_long_lines participate like real lines; the path must
        // neither panic nor lose the tail.
        let _env = EnvGuard::set(&[("EGR_CHUNK_OVERLAP_LINES", Some("3"))]);
        let src = format!("{}\nheader true", "x".repeat(500_000));
        let cs = chunk(&src);
        assert!(!cs.is_empty(), "chunks must exist");
        for c in &cs {
            assert!(c.start_line >= 1, "start_line must be 1-based");
            assert!(c.end_line >= c.start_line, "end >= start");
            // every pseudo-line is non-blank here, so no trailing-blank
            // truncation: the cited span and the text must agree exactly
            let span_lines = (c.end_line - c.start_line + 1) as usize;
            assert_eq!(
                c.text.split('\n').count(),
                span_lines,
                "text/span mismatch in {}..{}",
                c.start_line,
                c.end_line
            );
        }
        let covered: usize = cs.iter().map(|c| c.text.len()).sum();
        assert!(covered >= 499_000, "covered {}", covered);
    }
}
