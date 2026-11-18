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
    /// DERIVED from `locator`, never stored: `synthetic()` is
    /// `locator == Preview`. Kept as the pre-0.9 spelling so every existing
    /// consumer keeps its exact meaning, and derived so the two can never
    /// contradict each other on the wire (see `Locator::is_preview`).
    ///
    /// false = the text centres on a real query-term occurrence (a locator).
    /// true = vector-only hit: the text is a preview (first non-blank line),
    /// NOT a locator for the matched semantics.
    /// The complete source line `line` refers to, copied byte-for-byte from the
    /// chunk body, hard-capped at `QUOTE_MAX` chars.
    ///
    /// This is the field that makes a hit quotable without reading the file.
    /// `text` is a RENDERING (windows are re-centred, `\n`/`\r` flattened to
    /// spaces, `…` added), so even a non-synthetic `text` is not the file's
    /// characters. `quote` is: it is a whole line, untrimmed, with no elision
    /// characters added. When it is capped, `quote_truncated` says so instead
    /// of inventing a `…` inside the quote.
    ///
    /// `None` when there is no honest line to quote — the preview case, where
    /// `line` is the chunk START while `text` came from the first NON-BLANK
    /// line, so the two disagree about which line they are describing.
    pub quote: Option<String>,
    /// true when `quote` was cut at `QUOTE_MAX` chars. A truncated quote is a
    /// PREFIX of the line, never a reflowed or elided one.
    pub quote_truncated: bool,
    /// What kind of locator `line` is. Replaces the two-state `synthetic` flag
    /// with three states, and `synthetic` is kept as the derived
    /// `locator == Preview` so existing clients do not change meaning.
    pub locator: Locator,
}

/// How strong the claim behind `line` is. Three states because there are three
/// genuinely different situations, and collapsing the middle one into either
/// neighbour loses the only information that makes it usable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Locator {
    /// The lexical (BM25) leg independently supported this chunk, so the token
    /// occurrence is part of WHY the hit ranked. This is today's
    /// `synthetic: false`.
    Term,
    /// Already-ranked hit (rerank/static) where a query token genuinely occurs
    /// in the chunk body, at a line we can name — but the occurrence is not
    /// what ranked it. See `occurrence_snippet` for the decoy risk this label
    /// exists to disclose. A NEW state: no pre-0.9 hit could be this.
    Occurrence,
    /// No query token occurs in the body: a generated preview of the chunk
    /// head, not a locator at all. Today's `synthetic: true`.
    Preview,
}

impl MatchSnippet {
    /// The pre-0.9 `synthetic` flag, derived from `locator`. Reading it in a
    /// method rather than a field is the whole point: a second stored boolean
    /// is a second thing that can drift.
    pub fn synthetic(&self) -> bool {
        self.locator.is_preview()
    }
}

impl Locator {
    pub fn as_str(self) -> &'static str {
        match self {
            Locator::Term => "term",
            Locator::Occurrence => "occurrence",
            Locator::Preview => "preview",
        }
    }

    /// `synthetic` is DERIVED from this now, rather than stored beside it, so
    /// the two can never disagree on the wire.
    fn is_preview(self) -> bool {
        matches!(self, Locator::Preview)
    }
}

const SNIPPET_MAX: usize = 160;

/// Hard cap on `quote`, in CHARS (not bytes) so a CJK or emoji line is capped
/// the same way a Latin one is. 200 is comfortably longer than any real source
/// line and short enough that 100 hits cannot blow up the output.
pub const QUOTE_MAX: usize = 200;

/// The verbatim source line that absolute line `line` refers to, taken from the
/// chunk body at `line - start_line`.
///
/// Why the body and not the file: the chunk body IS the file's characters for
/// the lines it covers (`chunker` copies `&text[..]` slices, joined by `\n`),
/// and `MatchSnippet::line` is already defined as `start_line + newlines before
/// the match` — i.e. an index into exactly this body. So the quote costs a
/// slice, no read, no second definition of the line math.
///
/// Two honest limits, both stated rather than papered over:
/// - a line the chunker split for length (`> MAX_PIECE_CHARS`) is quoted as its
///   first piece, and since a piece is >2000 chars the 200-char cap makes
///   `quote_truncated` true — the same line number the existing `line` field
///   already uses for such a file.
/// - `None` when the offset is outside the body: the index's line math and the
///   body disagree, which is an inconsistency worth naming, not guessing past.
fn quote_of_line(body: &str, start_line: u32, line: u32) -> Option<(String, bool)> {
    let offset = line.checked_sub(start_line)? as usize;
    let raw = match body.lines().nth(offset) {
        Some(l) => l,
        None => {
            // Weird path: `line` is supposed to be derived from this very body.
            eprintln!(
                "warning: quote: line {line} is outside chunk starting at {start_line} \
                 ({} body lines) — emitting quote=null",
                body.lines().count()
            );
            return None;
        }
    };
    // `chars().take` cuts on a char boundary by construction — never mid-UTF-8.
    let capped: String = raw.chars().take(QUOTE_MAX).collect();
    let truncated = raw.chars().count() > QUOTE_MAX;
    Some((capped, truncated))
}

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
    located_snippet(body, start_line, tokens, Locator::Term)
}

/// The shared body of `lexical_snippet` and `occurrence_snippet`: one token
/// scan, one window, one line math — differing only in the CLAIM the caller is
/// entitled to make about the line it finds.
///
/// Splitting these two constructors instead of duplicating the scan is
/// deliberate: a second copy of the line arithmetic is exactly how
/// `match.line` drifted from the body in the first place.
///
/// `locator` is the label claimed when a token IS found. When none is found
/// the answer is always `Preview` — a label can describe a locator, it cannot
/// conjure one.
fn located_snippet(
    body: &str,
    start_line: u32,
    tokens: &[String],
    locator: Locator,
) -> MatchSnippet {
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
            // The located line, verbatim: this is the term case, so the quote
            // and the rendered window describe the same line. Computed once —
            // `quote_of_line` is the only place the line math is re-derived.
            let (quote, quote_truncated) = match quote_of_line(body, start_line, line_no) {
                Some((q, t)) => (Some(q), t),
                None => (None, false),
            };
            MatchSnippet {
                line: line_no,
                text,
                quote,
                quote_truncated,
                locator,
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

/// Snippet for an ALREADY-RANKED hit (rerank/static) where a query token does
/// genuinely occur in the chunk body.
///
/// Why this exists: `slice_words(body, n)` (`quick::mod`) joins whitespace, so
/// the text the judge scored has no newlines at all. Running the token scan
/// against that SLICE could only ever produce the chunk-start line, so such
/// hits were forced to `preview`. The chunk BODY was never rewritten, though —
/// `QuickHit::body` is the real text with its real newlines. Scanning the body
/// therefore yields a genuine line, which is what this constructor reports.
///
/// **The risk, stated in the label rather than hidden.** This line is not *why*
/// the hit ranked: the judge scored slice semantics, not this token's position.
/// It is only a claim that the token OCCURS there. Within a chunk of up to ~120
/// lines a token can sit in a completely unrelated corner — a decoy at the same
/// line number as the answer. `locator: "occurrence"` (never `"term"`) is what
/// makes that safe: `term` means the lexical leg put the chunk in the result,
/// `occurrence` means "the token is here, and we do not claim more". A caller
/// that needs certainty filters on `locator == "term"`; one that wants a hint
/// may use either.
///
/// Degrades to `preview_snippet` when no token occurs, so a paraphrase hit is
/// never worse than it was before this existed.
pub fn occurrence_snippet(body: &str, start_line: u32, tokens: &[String]) -> MatchSnippet {
    located_snippet(body, start_line, tokens, Locator::Occurrence)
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
        locator: Locator::Preview,
        // Nothing to quote: `line` here is the chunk START while `text` is the
        // first NON-BLANK line, which may be several lines later. Quoting the
        // chunk-start line would attach a whole line to a hit that never
        // pointed at it — a fabricated citation, worse than none.
        quote: None,
        quote_truncated: false,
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
            !s.synthetic(),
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
        assert!(s.synthetic());
        assert_eq!(s.text, "let semantic = match_here(); // first non-blank");
        assert_eq!(s.line, 10);
        // Long line is hard-capped at 160 chars with ellipsis.
        let long = "x".repeat(300);
        let s2 = preview_snippet(&long, 1);
        assert_eq!(s2.text.chars().count(), 161); // 160 + '…'
        assert!(s2.text.ends_with('…'));
        // Lexical path with stemmed-away token also degrades to synthetic.
        let s3 = lexical_snippet("nothing here matches", 7, &["zzz".to_string()]);
        assert!(s3.synthetic());
    }

    /// match.line must be ABSOLUTE in the file, not an offset in the chunk.
    #[test]
    fn snippet_line_is_absolute() {
        // Chunk starts at line 41; the term sits on its 3rd line.
        let body = "line one\nline two\nneedle here\nline four";
        let s = lexical_snippet(body, 41, &["needle".to_string()]);
        assert_eq!(s.line, 43, "41 + offset 2 = 43");
        assert!(s.text.contains("needle"));
        assert!(!s.synthetic());
    }

    // ---- `quote`: the verbatim line a citation points at -----------------

    /// The whole point of the field: `quote` is the file's characters, while
    /// `text` is a rendering. Same hit, and the two must be allowed to differ —
    /// `text` may flatten newlines and add `…`, `quote` may not.
    #[test]
    fn quote_is_the_verbatim_line_while_text_is_a_rendering() {
        let body = "line one\nline two\nneedle here\nline four";
        let s = lexical_snippet(body, 41, &["needle".to_string()]);
        assert_eq!(
            s.quote.as_deref(),
            Some("needle here"),
            "quote must be the complete line, not a window"
        );
        assert!(!s.quote_truncated);
        // A whole line is quoted even when the window cuts it short: text is
        // ~160 chars around the term, quote is the LINE the term is on.
        let long = format!("prefix {} suffix", "x".repeat(300));
        let body2 = format!("intro\n{long}\noutro");
        let s2 = lexical_snippet(&body2, 1, &["prefix".to_string()]);
        assert_eq!(s2.line, 2);
        assert_eq!(
            s2.quote.as_deref().map(|q| q.len()),
            Some(QUOTE_MAX),
            "quote is capped at QUOTE_MAX chars, not at the text window"
        );
        assert!(s2.quote_truncated, "capped quote must say so");
        assert!(
            !s2.quote.as_deref().unwrap().ends_with('…'),
            "a truncated quote must be a PREFIX — never an elided rendering"
        );
    }

    /// A quote must never be cut mid-UTF-8. Multi-byte characters are capped by
    /// CHARS, so a 200-char cap lands on a boundary even when every char is 3
    /// or 4 bytes.
    #[test]
    fn quote_truncation_lands_on_a_char_boundary() {
        // 400 three-byte chars: any BYTE cut at 200 would split one. The term
        // must sit ON this line — `quote` quotes the line the term was found
        // on, not the chunk start.
        let line: String = format!("needle {}", "世".repeat(400));
        let body = format!("intro\n{line}\nafter");
        let s = lexical_snippet(&body, 1, &["needle".to_string()]);
        assert_eq!(s.line, 2, "the term is on line 2");
        let q = s.quote.as_deref().expect("a located line must quote");
        assert_eq!(q.chars().count(), QUOTE_MAX, "cap is in CHARS");
        // The strongest check available: the quoted prefix must itself be a
        // valid str slice, which a mid-UTF-8 cut would have panicked on above.
        let want: String = line.chars().take(QUOTE_MAX).collect();
        assert_eq!(q, want);
        assert!(s.quote_truncated);
    }

    /// A preview has no honest line to quote: `line` is the chunk start while
    /// `text` comes from the first non-blank line, which may be far below it.
    /// Quoting the start line would attach a line the hit never pointed at.
    #[test]
    fn preview_has_no_quote() {
        let body = "\n\n\nactual content here";
        let s = preview_snippet(body, 10);
        assert!(s.synthetic());
        assert_eq!(s.line, 10, "preview line is the chunk start");
        assert_eq!(s.text, "actual content here", "text is line 13's content");
        assert_eq!(s.quote, None, "but line 10 is not what text describes");
        assert!(!s.quote_truncated);
    }

    /// The offset is derived from the same body, so an out-of-range line is an
    /// index inconsistency: quote must be null rather than a wrong line.
    #[test]
    fn quote_is_null_when_the_line_is_outside_the_body() {
        let got = quote_of_line("only\ntwo lines", 1, 9);
        assert_eq!(got, None, "line 9 does not exist in a 2-line body");
    }
}
