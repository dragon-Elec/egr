//! Token-limit policy: the ONE place that translates between the chunker's
//! char budget and a model's token budget.
//!
//! **Why this module exists.** The chunker's knob is in CHARS
//! (`--chunk-max-chars`, 500..=20000) and every model's limit is in TOKENS.
//! Nothing translated between the two: `--chunk-max-chars 20000` needs ~10 000
//! f2llm tokens at the measured chars/token ratio, the tokenizer's hardcoded
//! 2048-token cap cut the tail of every such chunk, and the only signal was an
//! `eprintln!` inside the backend — invisible when the model lived in
//! `egr serve`, whose stderr goes to `serve.log`. The 20000 was never a typo:
//! it was a legal value the tool advertised and then silently mis-embedded.
//!
//! The rules this module enforces, once:
//!   1. every token cap lives HERE and nowhere else; a grep for `MAX_TOKENS`
//!      must only ever find this file;
//!   2. [`preflight`] refuses a chunk cap that cannot fit, with the exact
//!      arithmetic, BEFORE any embedding happens;
//!   3. a text that IS cut is a hard error unless `--allow-truncation`, and
//!      its count travels to the caller — in-process counter or daemon wire
//!      field ([`Truncated`]) — so the number is never daemon-local;
//!   4. the arithmetic is conservative: `chars_per_token` is the WORST
//!      (lowest) ratio measured for that tokenizer, so the preflight
//!      over-estimates tokens and refuses rather than under-estimating and
//!      letting a chunk be cut;
//!   5. a vector produced from a TRUNCATED text is never written to the §9.1
//!      cache under the full text's key ([`cache_salt`]) — otherwise one
//!      `--allow-truncation` run would poison every later clean run.
//!
//! **Not a safety rail that can be raised blindly.** Token count feeds the
//! attention term directly: cost is O(S²) in sequence length, so raising the
//! limit is a quadratic RAM/time decision, and `--attention-units` caps the
//! batch a row is packed into, not one oversized row. Every message in this
//! module says so.

use anyhow::{Result, bail};

use crate::ceremony::Kind;
use crate::embedder::Embedder;

/// Env name of the token-limit override (tier 2 of §5's three-tier model).
/// Defined here, referenced everywhere else, so the string exists once.
pub const ENV_TOKEN_LIMIT: &str = "EGR_MAX_TOKENS";

/// Env name of the lossy-embedding opt-in. Flag-first by design: it is an
/// escape hatch, and `config.rs`'s rule is that such switches stay out of the
/// config file where they cannot be persisted by accident.
pub const ENV_ALLOW_TRUNCATION: &str = "EGR_ALLOW_TRUNCATION";

/// The default per-text token cap. Both backends hardcoded 2048 before this
/// module existed; keeping the number keeps every default run's vectors
/// byte-identical.
pub const DEFAULT_TOKEN_LIMIT: usize = 2048;

/// Largest positional ceiling any shipped model declares (gemma's
/// `max_position_embeddings`, 262144). The flag layer validates against this
/// before the backend kind is known; [`resolve`] then validates against the
/// real ceiling of the model that will actually load.
pub const CEILING_MAX: usize = 262_144;

/// Tokens the document ceremony adds on top of the chunk body
/// (`title: <file> | text: ` is ~10-20 tokens; 32 is headroom). The chunker
/// caps the BODY, so the preflight must reserve this or the translation is
/// off by the prefix.
pub const CEREMONY_TOKENS: usize = 32;

/// Per-model ceilings, by backend name (`config::Backend::as_str`).
/// `0` means "this backend has no tokenizer, so no token limit" (the stub).
pub fn ceiling_for(backend: &str) -> usize {
    match backend {
        "f2llm" => 40_960,
        "gemma" => 262_144,
        "stub" => 0,
        _ => CEILING_MAX,
    }
}

/// The per-backend constants, in one table. `None` = no token cap at all.
///
/// `chars_per_token` is a measured FLOOR, not an average: the preflight
/// divides by it to over-estimate tokens, so a value that is too HIGH lets a
/// real truncation through. `limits::tests::floors_are_below_measured_ratios`
/// re-measures against the real tokenizers and fails if a floor stops being a
/// floor.
///
/// **Measured 2026-11-13 with the shipped tokenizers, on the worst inputs
/// found, not on representative ones.** An earlier revision of this table
/// used 2.0/1.6 from code+prose+CJK and was simply wrong: dense C-style code
/// measures 1.59 (f2llm), hex 1.13 and dense emoji exactly 1.0 for BOTH.
///
/// The value is a COMPROMISE and the two constraints that set it are:
///   1. conservatism — a lower floor over-estimates tokens harder, so a
///      denser-than-floor input is more likely to be refused up front;
///   2. default legality — the preflight passes the chunker's DEFAULT
///      2000-char cap only when `(2048 - CEREMONY_TOKENS) * floor >= 2000`,
///      i.e. `floor >= 0.992`. A floor below that refuses every default
///      `egr index`, which is worse than any truncation it would prevent.
/// 1.0 is the smallest round value satisfying (2).
///
/// **The preflight is therefore necessary, not sufficient.** Scripts denser
/// than one char per token exist and measure far below 1.0 (CJK Extension B
/// 0.33 f2llm / 0.25 gemma, private-use 0.30 / 0.50, musical symbols
/// 0.50 / 0.29) — no floor that keeps (2) can cover them. Those are caught by
/// the per-text EXACT overflow evidence in the backends
/// ([`row_evidence`]), which is the real gate: the preflight refuses a chunk
/// CAP that provably cannot fit common text; the evidence refuses any text
/// that was actually cut, whatever its script.
///
/// Measured chars/token (higher = safer; the minimum is the floor):
///   - f2llm-80m: prose 4.50, CJK 2.00, minified JS 2.36, JSON 1.88, dense
///     code 1.59-1.67, base64 1.52, hex 1.13, emoji 1.00.
///   - gemma-2-q8: prose 4.50, CJK 1.60, minified JS 2.20, JSON 1.88, dense
///     code 1.50, base64 1.57, hex 1.13, emoji 1.00.
///
/// - f2llm-80m: `models/f2llm80/config.json` → `max_position_embeddings: 40960`.
/// - gemma-2-q8: `models/embeddinggemma-2/config.json` → `max_position_embeddings: 262144`.
fn table(kind: Kind) -> Option<(&'static str, usize, f64)> {
    match kind {
        // The stub hashes text; it has no tokenizer and no limit to exceed.
        Kind::Stub => None,
        Kind::F2llm => Some(("f2llm-80m", 40_960, 1.0)),
        Kind::Gemma => Some(("gemma-2-q8", 262_144, 1.0)),
        // hs1 is a JUDGE, not an embedder — but it is a tokenizer-backed model
        // all the same, and `quick`'s rerank can cut a pair's document. Its
        // ceiling is `max_position_embeddings: 8192` from
        // models/hs-rerank-1/config.json. This entry is what lets the same
        // `--max-tokens` policy and the same refusal messages apply to the
        // judge; it can never reach `Store::init`, which only sees embedders.
        Kind::Judge => Some(("hs-rerank-1", 8192, 1.0)),
        // A static table has no positional ceiling at all: the graph is
        // Gather -> DequantizeLinear -> masked ReduceSum, so sequence length
        // never enters a quadratic term and there is nothing to refuse. `None`
        // (the stub's answer) is honest; a large number would invite the
        // preflight to refuse text the model can embed.
        Kind::Static => None,
    }
}

/// Human model name for messages, from a `model_id` (which carries artifact
/// hashes and is unreadable in a hint).
pub fn model_name_for(model_id: &str) -> &'static str {
    match Kind::from_model_id(model_id) {
        Kind::F2llm => "f2llm-80m",
        Kind::Gemma => "gemma-2-q8",
        Kind::Judge => "hs-rerank-1",
        Kind::Stub => "stub",
        Kind::Static => "potion-code-16m-v2",
    }
}

/// The resolved policy for one run: which model, what its real ceiling is,
/// and the limit this run applies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    pub kind: Kind,
    /// Model name for messages (`f2llm-80m`, `gemma-2-q8`).
    pub name: &'static str,
    /// The cap actually handed to the tokenizer.
    pub token_limit: usize,
    /// The model's own positional maximum (`max_position_embeddings`).
    pub model_ceiling: usize,
    /// Conservative chars-per-token floor (see [`table`]).
    pub chars_per_token: f64,
}

impl Limits {
    /// Largest chunk cap (in chars) that provably fits under this limit.
    pub fn max_safe_chars(&self) -> usize {
        ((self.token_limit.saturating_sub(CEREMONY_TOKENS)) as f64 * self.chars_per_token).floor()
            as usize
    }
}

/// The policy for `kind` pinned to `token_limit`, with no environment read —
/// for callers where the limit is already decided (a test, or a caller that
/// resolved it earlier). `None` for a backend with no cap.
pub fn fixed(kind: Kind, token_limit: usize) -> Option<Limits> {
    table(kind).map(|(name, ceiling, chars_per_token)| Limits {
        kind,
        name,
        token_limit,
        model_ceiling: ceiling,
        chars_per_token,
    })
}

/// Resolve the token limit for `kind` from the resolved environment
/// (`EGR_MAX_TOKENS`, which `Config::apply` has already filled from the
/// flag/TOML tiers). `Ok(None)` for a backend with no cap.
///
/// An override that is not a number, is zero, or exceeds the model's real
/// positional ceiling is an ERROR naming the reason — never a silent clamp.
/// Clamping `--max-tokens 100000` down to 40960 would run an inference the
/// caller did not ask for; refusing tells them the ceiling exists.
pub fn resolve(kind: Kind) -> Result<Option<Limits>> {
    let Some((name, ceiling, _floor)) = table(kind) else {
        if std::env::var_os(ENV_TOKEN_LIMIT).is_some() {
            eprintln!(
                "warning: {ENV_TOKEN_LIMIT} is inert for the stub backend (it hashes text; \
                 there is no tokenizer to cap)"
            );
        }
        return Ok(None);
    };
    let token_limit = match std::env::var(ENV_TOKEN_LIMIT) {
        Err(_) => DEFAULT_TOKEN_LIMIT,
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(n) if n >= 1 && n <= ceiling => n,
            Ok(n) if n > ceiling => bail!(
                "{ENV_TOKEN_LIMIT}={n} exceeds {name}'s positional ceiling {ceiling} \
                 (max_position_embeddings) — the model cannot attend to a longer sequence, so \
                 the request would silently be cut back to the model's real maximum. Attention \
                 cost also grows with the SQUARE of sequence length, and --attention-units \
                 bounds the batch a row is packed into, not one oversized row. Use a value in \
                 1..={ceiling}."
            ),
            Ok(_) => bail!("{ENV_TOKEN_LIMIT}=0 is not a usable token limit"),
            Err(_) => bail!("{ENV_TOKEN_LIMIT}={raw:?} is not a number (expected 1..={ceiling})"),
        },
    };
    Ok(fixed(kind, token_limit))
}

/// True when the caller explicitly opted into lossy embedding
/// (`--allow-truncation` sets `EGR_ALLOW_TRUNCATION=1`).
pub fn allow_truncation() -> bool {
    std::env::var_os(ENV_ALLOW_TRUNCATION).is_some_and(|v| v != "0")
}

/// What one token cap cut. `Default` = nothing lost. Travels to the daemon's
/// clients over the wire, hence the plain data shape (no references, no
/// per-backend types).
///
/// **COORDINATE SYSTEM — the contract, break it and a refusal names the
/// wrong file.** Every row-indexed field (`first_row`, and `slots` as the
/// row count) describes the array the CALLER passed to `embed_batch`, not
/// a length-homogeneous inference slice inside a backend. Both shipped
/// backends bucket a large batch into smaller `infer` slices (f2llm even
/// re-orders them by token length), and `count_truncations` enumerates the
/// slice it is given, so evidence recorded slice-locally would hand
/// `store::cache` a row of the wrong array — reproduced on a real index: a
/// two-file root where `dense_cjk.txt` was cut and the refusal named
/// `dense.js`, because f2llm sorted the dense text into the last bucket and
/// slice-local row 0 was reported as batch row 0. A plausible wrong answer,
/// not a crash — the exact bug class this struct's contract exists to kill.
///
/// The rule: a backend that skips or permutes caller rows before tokenizing
/// MUST fold each slice's evidence through [`Truncated::remap`] (with the
/// slice's own row map) before accumulating — `f2llm.rs` (permutation) and
/// `embedder.rs` (offset) show the two shapes. Evidence for the caller's
/// whole batch is caller-coordinate by construction; anything narrower is
/// the backend's job to translate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Truncated {
    /// Texts whose tail was dropped (cumulative over the embedder's life).
    pub count: u64,
    /// Size of the batch that contained the worst cut recorded so far.
    pub slots: usize,
    /// Row of the worst cut text in that batch.
    pub first_row: usize,
    /// Token count the worst cut text would have needed in full.
    ///
    /// WORST, not most recent: the refusal message calls this "the worst",
    /// and the number that tells a user how far to raise `--max-tokens` (or
    /// how far to lower `--chunk-max-chars`) must be the largest cut they
    /// suffered, not whichever batch happened to finish last. A batch that cut
    /// a 3984-token text followed by one that cut a 2100-token text used to
    /// report "the worst needs 2100" — a false number in the one message that
    /// exists to explain the fix. See `accumulate`.
    ///
    /// `slots` and `first_row` travel WITH it: they describe the same batch and
    /// the same text, so maxing one without the other would describe a row that
    /// never had these tokens.
    pub first_tokens: usize,
    /// The limit that did the cutting; always set by a capped backend from
    /// construction, so the cache salt and the messages have a real number.
    pub limit: usize,
}

impl Truncated {
    pub fn is_clean(&self) -> bool {
        self.count == 0
    }

    /// Translate SLICE-LOCAL evidence (from one `infer` slice of a batched
    /// backend) into the row coordinates of the array the caller passed to
    /// `embed_batch` — the contract step that keeps this struct's coordinate
    /// system honest; see the struct docs for the wrong-file failure it
    /// prevents.
    ///
    /// `rows[r]` is the caller-batch row of slice-local row `r` (f2llm: a
    /// sort permutation; gemma: the identity map `start + r`);
    /// `batch` is the size of the caller's array, so `slots` reports the
    /// batch the CALLER handed over, not the internal slice. `count` and
    /// `first_tokens` are positional facts about the text itself and pass
    /// through unchanged.
    pub fn remap(local: Truncated, rows: &[usize], batch: usize) -> Truncated {
        if local.is_clean() {
            return local;
        }
        // Slice-local `first_row` is valid by construction (`count_truncations`
        // only sets it where it enumerated); a mismatch here is a backend
        // wiring bug, not a runtime condition.
        assert!(
            local.first_row < rows.len(),
            "internal: slice-local first_row {} outside slice of {} rows",
            local.first_row,
            rows.len()
        );
        Truncated {
            first_row: rows[local.first_row],
            slots: batch,
            ..local
        }
    }
}

/// One tokenized row's `(kept ids, dropped ids)`. `dropped > 0` is exact
/// evidence of a cut — the tokenizer keeps the remainder in
/// `Encoding::overflowing`, so this is not a length heuristic (the old
/// `ids.len() >= limit` check both missed nothing and mislabelled a text that
/// fit exactly).
///
/// This is the ONLY function in the crate that reads overflow pieces, which is
/// why the `tokenizers` type appears here.
pub fn row_evidence(enc: &tokenizers::Encoding) -> (usize, usize) {
    let dropped = enc
        .get_overflowing()
        .iter()
        .map(|e| e.get_ids().len())
        .sum();
    (enc.get_ids().len(), dropped)
}

/// Count the texts a cap cut, given one `(kept, dropped)` pair per row of the
/// batch. Row indices in the result are LOCAL to the `rows` iterator given
/// here — a batched backend that slices or permutes before calling this
/// must fold the result through [`Truncated::remap`] before it accumulates
/// into an embedder's `Truncated` (see that struct's contract). A caller
/// that tokenizes the caller's array whole needs no remap.
pub fn count_truncations(limit: usize, rows: impl Iterator<Item = (usize, usize)>) -> Truncated {
    let mut t = Truncated {
        limit,
        ..Default::default()
    };
    for (row, (kept, dropped)) in rows.enumerate() {
        t.slots = row + 1;
        if dropped == 0 {
            continue;
        }
        if t.count == 0 {
            t.first_row = row;
            t.first_tokens = kept + dropped;
        }
        t.count += 1;
    }
    t
}

/// Fold one batch's evidence into an embedder's cumulative counter.
///
/// The count adds up; the DETAIL (`first_row`/`first_tokens`/`slots`) keeps the
/// WORST cut seen, not the most recent one. The refusal message calls
/// `first_tokens` "the worst needs {} tokens", so keeping the latest batch made
/// that sentence false whenever a later batch cut a shorter text — measured
/// shape: batch A cuts 3984 tokens, batch B cuts 2100, the user is told "the
/// worst needs 2100" and lowers their chunk cap by the wrong amount.
///
/// `first_row`/`slots` are updated WITH `first_tokens` and only when it wins,
/// because they are a triple describing one cut in one batch. Taking the max of
/// one without the others would describe a row that never had those tokens.
/// `limit` is a property of the cap, not of a cut, so it is always refreshed.
///
/// One function so the two backends cannot drift in how they accumulate.
/// `batch` must already be in CALLER coordinates (see [`Truncated`] and
/// [`Truncated::remap`]).
pub fn accumulate(total: &mut Truncated, batch: Truncated) {
    if batch.is_clean() {
        return;
    }
    let first = total.count == 0;
    total.count += batch.count;
    if first || batch.first_tokens > total.first_tokens {
        total.slots = batch.slots;
        total.first_row = batch.first_row;
        total.first_tokens = batch.first_tokens;
    }
    total.limit = batch.limit;
}

/// The refusal for a batch that lost a tail, as a typed error: a caller that
/// knows chunk paths (`store::cache`) downcasts to name the exact file instead
/// of "text 3 of this page". Every other layer gets the full arithmetic
/// through `Display`.
#[derive(Debug)]
pub struct TruncationRefusal {
    pub info: Truncated,
    pub model: String,
    /// A daemon answered: it keeps the limit it was started with, so a fresh
    /// daemon is part of the remedy.
    pub via_daemon: bool,
    /// The offending text's identity, when the caller knows it.
    pub named: Option<String>,
}

impl std::fmt::Display for TruncationRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let t = &self.info;
        let subject = self.named.as_deref().unwrap_or("an indexed chunk");
        // Deliberately NOT a "N of M" ratio: `count` is what THIS call lost
        // (see `enforce`) while `slots` describes one internal batch, and a
        // batched backend splits a caller's page into several inference
        // buckets. The first version of this message printed "2 of 1 text(s)
        // in that batch" on real input. The number the caller needs is how
        // many texts it handed over lost data, plus the largest full length.
        let plural = if t.count == 1 { "text" } else { "texts" };
        let verb = if t.count == 1 { "exceeds" } else { "exceed" };
        // Where the loss happened decides how much of the arithmetic can be
        // stated. In-process, `slots`/`first_tokens` are real (the backend
        // tokenized the rows). Over the daemon only the COUNT crosses the
        // wire, so quoting `limit` as the cutting limit and printing
        // "0 tokens, in a batch of 0" would be two false claims about numbers
        // the client never saw — the daemon's own limit is not observable
        // from here, and the client's may differ from it.
        let loss = if self.via_daemon {
            format!(
                "the daemon reported {} {plural} cut by the token cap it was started with \
                 (this client's --max-tokens/{ENV_TOKEN_LIMIT} is {})",
                t.count, t.limit
            )
        } else {
            format!(
                "{} {plural} in this request {verb} the {}-token limit (the worst needs {} \
                 tokens, in a batch of {})",
                t.count, t.limit, t.first_tokens, t.slots
            )
        };
        let daemon_note = if self.via_daemon {
            " A daemon answered this call and keeps the --max-tokens it was started with: \
             `egr serve --stop` and re-run so a fresh daemon inherits your setting."
        } else {
            ""
        };
        write!(
            f,
            "refusing to embed {subject}: {loss}. The tail would be silently dropped. \
             Remedies: lower --chunk-max-chars so every chunk fits, raise the limit with \
             --max-tokens/{ENV_TOKEN_LIMIT} for {}, or opt into lossy embedding with \
             --allow-truncation (the count is then reported in `index --json` as \
             \"truncated\").{}",
            self.model, daemon_note
        )
    }
}

impl std::error::Error for TruncationRefusal {}

/// Snapshot the cumulative truncation count BEFORE an `embed_batch` call.
pub fn mark<E: Embedder + ?Sized>(e: &E) -> u64 {
    e.truncated().count
}

/// Fail the run if the batch that just finished lost text. `since` is the
/// [`mark`] taken immediately before the call; `label` names the offending
/// text when the caller knows it (a file path, "the query").
///
/// This is where the no-silent-success policy lives: the backends only
/// record, and every caller that can attribute the loss runs this. A caller
/// that must not fail (the daemon, whose client owns the policy) reports the
/// count instead.
pub fn enforce<E: Embedder + ?Sized>(e: &E, since: u64, label: Option<String>) -> Result<()> {
    enforce_truncated(e.truncated(), since, e.model_name(), e.via_daemon(), label)
}

/// [`enforce`] on raw evidence, for a caller that is NOT an `Embedder`.
///
/// The judge (`crate::judge`) is the reason: it scores pairs and owns no
/// vector, so it cannot implement `Embedder` — and duplicating the refusal
/// arithmetic in a second place is how two policies drift. One definition,
/// two front doors.
pub fn enforce_truncated(
    evidence: Truncated,
    since: u64,
    model: &str,
    via_daemon: bool,
    label: Option<String>,
) -> Result<()> {
    let mut t = evidence;
    if t.count <= since || allow_truncation() {
        return Ok(());
    }
    // Report what THIS call lost, not the embedder's lifetime total: a caller
    // that enforces after every batch would otherwise quote a cumulative
    // number as if it described one batch (the first version printed
    // "2 of 1 text(s) in that batch" on real input). `since` is exactly the
    // count at the mark taken before the call.
    //
    // `slots`/`first_row`/`first_tokens` stay CUMULATIVE detail — the worst cut
    // over the embedder's life, per `accumulate`'s contract — and are
    // deliberately not narrowed to the window `count` describes. They are
    // documented as facts about a cut text, not a ratio against `count`, and
    // the message reads them as "the worst", which is honest either way: the
    // worst cut of the lifetime is always >= the worst cut in this window, so
    // the reported length can overstate but never understate. Resetting them
    // at `since` would need the backends to publish windowed detail, i.e. a
    // second coordinate system for no gain in truth; the number the user acts
    // on (`--max-tokens` / `--chunk-max-chars`) is a ceiling, and the worst
    // cut they have ever suffered is the correct one to plan against.
    t.count -= since;
    Err(TruncationRefusal {
        info: t,
        model: model.to_string(),
        via_daemon,
        named: label,
    }
    .into())
}

/// Refuse a chunk cap that provably cannot fit the token limit — the
/// translation that never existed between the chunker (chars) and the model
/// (tokens). Runs before any embedding; `cap_chars` is the chunker's
/// EFFECTIVE cap, not the raw argv.
///
/// Returns `Ok` when the caller explicitly asked for lossy embedding
/// (`--allow-truncation`): then the cut is deliberate and the reported count
/// is the signal, not a refusal.
pub fn preflight(l: &Limits, cap_chars: usize, via_daemon: bool) -> Result<()> {
    if allow_truncation() || cap_chars <= l.max_safe_chars() {
        return Ok(());
    }
    let safe = l.max_safe_chars();
    let body_tokens = (cap_chars as f64 / l.chars_per_token).ceil() as usize;
    let total_tokens = body_tokens + CEREMONY_TOKENS;
    let daemon_note = if via_daemon {
        " A daemon answered this invocation: `egr serve --stop` first if you want the new \
         setting to take effect for it."
    } else {
        ""
    };
    bail!(
        "--chunk-max-chars {cap_chars} cannot fit the {} token limit — {cap_chars} chars / \
         {:.1} chars-per-token (worst measured) = {body_tokens} tokens, + {CEREMONY_TOKENS} \
         tokens of ceremony = {total_tokens} > {}-token limit. Remedies: lower \
         --chunk-max-chars to <= {safe} chars; raise the limit with \
         --max-tokens/{ENV_TOKEN_LIMIT} (<= {}, {}'s max_position_embeddings — note that \
         attention cost grows with the SQUARE of sequence length and --attention-units bounds \
         the batch a row is packed into, not one oversized row); or opt into lossy embedding \
         with --allow-truncation, which reports the count in `index --json` as \"truncated\". \
         A large chunk cap never silently raises a model's budget.{}",
        l.name,
        l.chars_per_token,
        l.token_limit,
        l.model_ceiling,
        l.name,
        daemon_note
    )
}

/// Salt for the §9.1 embedding-cache keys of a run that may embed lossy text.
///
/// Empty — today's exact behaviour — unless `--allow-truncation` is in
/// effect, so no clean run's cache changes. Under truncation the salt encodes
/// the limit: the vector written for a truncated text must never be served to
/// a later run that would embed the full text (the key is otherwise the
/// blake3 of the SLICED string, which says nothing about the cut). The client
/// resolves the limit from its own flag/env/TOML tiers; a daemon with a
/// different limit only makes the salt more conservative (a mismatched salt
/// costs a re-embed, never a wrong vector).
pub fn cache_salt(model_id: &str) -> String {
    if !allow_truncation() {
        return String::new();
    }
    match resolve(Kind::from_model_id(model_id)) {
        Ok(Some(l)) => format!("egr-truncated@{}|", l.token_limit),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod cachemap_tests;
