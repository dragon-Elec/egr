//! `egr quick`: one-shot semantic retrieval over a tree that has NEVER been
//! indexed — walk, chunk, static filter, optional rerank, print, exit.
//!
//! No index directory, no persistent state, nothing written into the target
//! tree (SPEC §2.7). The point is foreign trees (a dependency, an extracted
//! archive, someone else's repo) where `egr index` costs ~5 min and the cache
//! cannot help because the tree will not be queried twice.
//!
//! # Memory model (measured — regression-guarded by the tests)
//!
//! Peak RSS is **O(retained text + model + vectors)**, and the retained-text
//! term is hard-bounded independent of tree size:
//!
//!   - **Pass 1 is O(1) memory**: enumerate, stat, count. No file body is
//!     opened (binary-unfriendly files are only *sniffed*, 8 KB read into a
//!     stack buffer, never retained). The budget and byte guards abort the
//!     walk **the moment** the projection trips — a 15 GB tree is refused
//!     while pass 1 is still walking it, not after.
//!   - **Pass 2 retains each body exactly once**, in one contiguous
//!     `String` arena; chunks reference `(offset, len)` slices of it. There
//!     is deliberately no second copy of the corpus anywhere on the path to
//!     the embedder (the first version cloned every body into a
//!     `Vec<String>` for the tokenizer and OOM'd on a 15 GB tree: the gate
//!     fired, but only after the corpus was already resident — a gate after
//!     the damage is not a gate).
//!   - **Two guards, two failure modes.** `--budget SECONDS` (default 10)
//!     refuses a tree that projects too slow; `--max-bytes N` (default
//!     64 MB of on-disk text) refuses a tree that would not fit in RAM
//!     regardless of speed. One must never be the only guard.
//!
//! Measured (i5-12400F, 6C): 2 MB tree/1 k chunks — pass 1 ≈ 0 ms, pass 2
//! ≈ 20 ms, peak RSS ~197 MB (that is the two models, not the text; the
//! same run with `--fast` is ~197 MB with potion alone). `/usr` (15 GB,
//! 1.39 M chunks projected): refused in ~1 s at the byte guard with
//! flat ~0 MB of retained text — see `tests::refusal_happens_*`.
//!
//! Two stages (measured, not projected — see the per-module docs):
//!   1. **static filter** — `potion-code-16M-v2` int8 ONNX over every chunk
//!      (`potion.rs`), ~880 chunks/s, batch 64;
//!   2. **f2llm rerank** — the normal backend via `build_embedder()` over a
//!      SLICED candidate set, ONE `embed_batch` call (a socket round trip per
//!      slice would erase the daemon's ~6 ms warm win).
//!
//! Candidate set = `static_top(15|25) ∪ bm25_top(10)` (dedup, cap 28) — a
//! union with per-leg quotas, NOT a fused-then-cut list: equal-weight RRF of
//! static+BM25 measured 4× WORSE than static alone on paraphrase queries
//! because BM25 scores zero there and dilutes. Union first; the rerank score
//! decides output order.
//!
//! Refusals are honest (SPEC §2.6): a projected-oversize tree is refused
//! BEFORE any body is retained (never subsampled — a recall lie), and an
//! all-binary tree exits 1 with counts named.

mod fts;
mod locator;
mod rerank;

#[cfg(test)]
mod judge_tests;
#[cfg(test)]
mod lex_state_tests;
#[cfg(test)]
mod locator_wiring_tests;
mod potion;
pub(crate) mod render;
pub(crate) mod route;
#[cfg(test)]
mod tests;

use anyhow::{Result, bail};
use std::collections::HashMap;
use std::path::Path;

use crate::chunker;
use crate::commands::FileStats;
use crate::commands::fs::{MAX_FILE_BYTES, canonical, collect_files};
use crate::limits;
use crate::search;
use crate::store;

/// Rerank slice length in words (~110 words ≈ 150 tokens) — the DEFAULT; the
/// live value comes from `--rerank-slice-words` / `EGR_RERANK_SLICE_WORDS`.
/// Measured against whole-chunk rerank on the same query set: sliced 8/12
/// rank-1 at 2.59 s vs whole 3/12 at 4.62 s — slicing is both faster (f2llm
/// truncates at 2048 tokens) and better (whole chunks are ~700 tokens of
/// padding around the signal). Slices are cut from the chunk head. `0` means
/// "use the whole chunk" (no slicing); see `slice_words`.
pub(crate) const SLICE_WORDS: usize = 110;

/// Default retained-text ceiling, overridable by `--max-bytes`. 64 MB of
/// on-disk text ≈ ≤64 MB of arena + ~64k chunks × ~300 B of metadata
/// (path/line/index rows) ≈ well under 150 MB of process overhead while
/// still being ~30× the reference 2 MB corpus. A 15 GB tree trips this
/// instantly and OOM becomes impossible on any machine with ≥512 MB free.
pub(crate) const DEFAULT_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// One `egr quick` invocation, after argv massaging (k already clamped,
/// budget/max-bytes already validated > 0).
pub(crate) struct QuickOptions<'a> {
    pub query: &'a str,
    pub target: &'a Path,
    pub k: usize,
    /// Render-level choice is applied by `render` (the command passes it
    /// through); `run` itself is rendering-free.
    pub per_file: usize,
    pub fast: bool,
    pub budget_s: f64,
    /// O(1)-guard ceiling on retained text (bytes on disk of accepted files).
    pub max_bytes: u64,
    pub no_ignore: bool,
    /// Rerank slice length in words; `0` = whole chunk (no slicing).
    pub rerank_slice_words: usize,
    /// Explicit overrides for the query-shape router (static depth, BM25
    /// quota, union cap). `None` = the shape default (`auto`).
    pub overrides: route::Overrides,
    /// Which judge decides stage 2's order (`--judge`/`EGR_JUDGE`; the
    /// default is hs1 — measured better on the probe stratum).
    pub judge: crate::judge::Choice,
    /// Whether the user NAMED that judge. A default whose artifacts are
    /// missing falls back to the embedder with a note; an explicit request
    /// fails naming the files (`judge::open_with`).
    pub judge_explicit: bool,
    /// Window-locator mode (`--locator` / `EGR_LOCATOR`). Default `Off`.
    pub locator: LocatorMode,
}

/// What the static window locator is allowed to do to the rerank ORDER.
///
/// Both live modes are RANKING changes only: no embedded text changes, so
/// neither enters `ceremony::document_digest` (memory #3147 — the same
/// reasoning that keeps `--union-cap` and `--rerank-slice-words` out: a knob
/// that reorders candidates cannot make an index stale).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum LocatorMode {
    /// Today's behaviour: judged slices, ordered by judge score.
    #[default]
    Off,
    /// Windowed candidates are JUDGED on their located window instead of the
    /// head slice; short candidates are unchanged. One judge draw per
    /// candidate, so this is the 1.00x-cost arm — measured 47/48 found@10,
    /// 35/48 top1, .8083 MRR on the probe corpus.
    Pick,
    /// Candidates are judged on today's slice, then ordered by RRF(k=60) of
    /// the judge rank and the locator's rank. Measured 46/48 found@10, 36/48
    /// top1, .8154 MRR. **Costs a second judge draw on every windowed
    /// candidate** — see `timings.locator_pairs` and CLI.md; the multiplier is
    /// `1 + windowed/total`.
    MaxSimRrf,
}

impl LocatorMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            LocatorMode::Off => "off",
            LocatorMode::Pick => "pick",
            LocatorMode::MaxSimRrf => "maxsim-rrf",
        }
    }
}

/// One chunk of one file, with REAL source line numbers from the chunker —
/// never chunk ordinals (the brief's contract; `line` is what the result
/// `match` anchors on). `body` is a range into the ONE arena `String`
/// holding the whole retained corpus — the text exists once, not once per
/// chunk (see the memory model above).
pub(crate) struct QuickChunk {
    pub path: String,
    pub line: u32,
    pub line_end: u32,
    pub offset: u32,
    pub len: u32,
}

/// Pass-1 census: files walked, bytes that pass 2 would retain, and the
/// projected chunk count from `ceil(bytes / chunk_char_cap)` (erring high:
/// a chunk is ≤ 2000 chars but also ≤ ~60 lines, so byte-based projection
/// over-counts short-line files — safe for a refusal gate, which is the
/// only thing that consumes it).
pub(crate) struct Census {
    pub files: usize,
    /// Retained-text ceiling actually consumed (bytes of accepted files). Kept
    /// for the JSON error paths and future telemetry even when the guards
    /// pass — a refusal message that does not name the bytes it refused is
    /// a worse error.
    #[allow(dead_code)]
    pub text_bytes: u64,
    pub est_chunks: f64,
    /// Counters only; bodies are never touched in pass 1 (except the 8 KB
    /// binary sniff, which reads into a stack buffer and drops it).
    pub stats: FileStats,
}

/// Pass 1 — bounded census, nothing retained. `budget_s`/`max_bytes` are
/// the guards: the walk aborts with the refusal error the MOMENT either is
/// exceeded, even mid-tree. Checking after the walk would enumerate 15 GB
/// before refusing; checking per file makes the refusal O(position of the
/// file that crosses the line), which on /usr is ~1 s.
fn census(
    target: &Path,
    no_ignore: bool,
    budget_remaining: f64,
    max_bytes: u64,
    rerank: bool,
    union_cap: usize,
) -> Result<Census> {
    let mut stats = FileStats::default();
    let chunk_cap = chunker::CHUNK_MAX_CHARS as f64;
    let files = collect_files(target, target, &mut stats, no_ignore)?;
    let mut bytes: u64 = 0;
    let mut text_files = 0usize;
    let mut last_est = 0f64;
    for f in files {
        // Metadata-only pass: NUL sniffs cost 8 KB reads; opens happen once
        // per file in pass 2, never here (so the no-retention-before-refusal
        // test can count them).
        let Ok(meta) = std::fs::metadata(&f) else {
            stats.failed += 1;
            continue;
        };
        if meta.len() > MAX_FILE_BYTES {
            stats.too_big += 1;
            continue;
        }
        // Read-SNIFF (not retain): 8 KB into a stack buffer. Files with NUL
        // are counted binary and excluded from both gates' byte budgets.
        let textual = {
            use std::io::Read;
            let mut buf = [0u8; 8192];
            match std::fs::File::open(&f).and_then(|mut fh| fh.read(&mut buf)) {
                Ok(n) => {
                    if buf[..n].contains(&0) {
                        stats.binary += 1;
                        false
                    } else {
                        true
                    }
                }
                Err(_) => {
                    // Foreign tree: unreadable ≠ fatal (pass 2 counts the
                    // same file `failed`; one permission error must not stop
                    // the census from naming the tree's real size).
                    stats.failed += 1;
                    false
                }
            }
        };
        if !textual {
            continue;
        }
        bytes = bytes.saturating_add(meta.len());
        text_files += 1;
        last_est = bytes as f64 / chunk_cap;
        if bytes > max_bytes {
            bail!(
                "quick would retain {} MB of text, over --max-bytes {} MB \
                 — narrow <path> to a smaller subtree; or run `egr index <path>` once \
                 and use `egr search` after that (later queries cost ~ms each); or \
                 raise --max-bytes if you have the memory for it",
                bytes / (1024 * 1024),
                max_bytes / (1024 * 1024)
            );
        }
        if route::projected_seconds(last_est, rerank, union_cap) > budget_remaining {
            bail!(
                "budget exceeded: quick projects over {}s at ~{} chunks ({} MB of text) \
                 — narrow <path> to a smaller subtree; or run `egr index <path>` once \
                 and use `egr search` after that (later queries cost ~ms each); or \
                 raise --budget",
                budget_remaining as u64,
                last_est as u64,
                bytes / (1024 * 1024)
            );
        }
    }
    Ok(Census {
        files: text_files,
        text_bytes: bytes,
        est_chunks: last_est,
        stats,
    })
}

/// Pass 2 — read and chunk the files pass 1 accepted. Retention starts
/// here, so it only runs after both guards passed. A read failure inside a
/// *textual* file (raced delete, etc.) counts `failed` — never aborts the
/// run (§2.5 counting-only skips; a `?` here would make quick unusable on
/// exactly the messy trees it exists for).
#[allow(clippy::too_many_arguments)]
fn retain_tree(
    target: &Path,
    no_ignore: bool,
    stats: &mut FileStats,
) -> Result<(Vec<QuickChunk>, String)> {
    let files = collect_files(target, target, stats, no_ignore)?;
    let mut arena = String::new();
    let mut out = Vec::new();
    for f in files {
        let Ok(meta) = std::fs::metadata(&f) else {
            stats.failed += 1;
            continue;
        };
        if meta.len() > MAX_FILE_BYTES {
            stats.too_big += 1;
            continue;
        }
        {
            use std::io::Read;
            let mut buf = [0u8; 8192];
            match std::fs::File::open(&f).and_then(|mut fh| fh.read(&mut buf)) {
                Ok(n) if buf[..n].contains(&0) => {
                    stats.binary += 1;
                    continue;
                }
                Ok(_) => {}
                Err(_) => {
                    stats.failed += 1;
                    continue;
                }
            }
        }
        let Ok(text) = std::fs::read_to_string(&f) else {
            stats.non_utf8 += 1;
            continue;
        };
        let path = f.display().to_string();
        for c in chunker::chunk(&text) {
            let offset = arena.len();
            arena.push_str(&c.text);
            out.push(QuickChunk {
                path: path.clone(),
                line: c.start_line,
                line_end: c.end_line,
                offset: offset as u32,
                len: c.text.len() as u32,
            });
        }
    }
    Ok((out, arena))
}

fn chunk_body<'a>(arena: &'a str, c: &QuickChunk) -> &'a str {
    &arena[c.offset as usize..(c.offset + c.len) as usize]
}

/// Per-stage wall time, same contract as `search`'s `timings_ms` (SPEC §2.5):
/// integers in milliseconds, `0` means the stage did NOT run. `--fast` must
/// report `rerank=0 embedder_load=0` so "the rerank model was not loaded" is
/// machine-checkable, exactly like `--vector-weight 0` on `search`.
#[derive(Default)]
pub(crate) struct QuickTimings {
    pub walk: u64,
    pub static_ms: u64,
    pub fts: u64,
    pub rerank: u64,
    /// Load cost of the JUDGE, in ms; 0 when the daemon served it (the
    /// cosine arm) or no rerank ran. Kept separate from
    /// `embedder_load` ON PURPOSE: the judge is not the index embedder, and
    /// one number carrying both would make "which model did this run pay
    /// for?" unanswerable — the exact conflation `timings_ms` exists to
    /// prevent. `--judge embedder` fills this from the embedder's own
    /// constructor, so the two fields agree there by construction.
    pub judge_load: u64,
    /// Legacy field, still emitted for parser compatibility: for `quick` it
    /// was always the RERANK backend's load, never the index embedder's.
    /// `judge_load` is the honest name; both carry the same value.
    pub embedder_load: u64,
    pub session_load: u64,
    pub tokenizer_load: u64,
    /// Socket round trips for the rerank; 0 in-process / `--fast`.
    pub daemon: u64,
    /// Time inside `judge.score()` itself — the number to compare across
    /// transports. `judge_load` is what the process paid to OPEN the judge and
    /// `daemon` is only the socket time, so neither answers "how long did
    /// scoring take?" on its own.
    pub judge: u64,
    /// Time spent in the static window locator (table load + window scoring),
    /// in ms; 0 when `--locator off` or no rerank ran.
    pub locator: u64,
    /// Judge pairs this run actually paid. Emitted so the locator's cost is
    /// machine-checkable rather than a claim: `maxsim-rrf` pays a second draw
    /// on every windowed candidate, and a report that says otherwise is how
    /// this number came to be needed.
    pub judge_pairs: usize,
    pub via_daemon: bool,
    pub total: u64,
}

/// Which of the three possible fates the transient lexical (BM25) leg had on
/// this run. `QuickHit::leg_lex` and `QuickHit::bm25` are `None` in all three,
/// so a caller reading `null` alone cannot tell "the leg never looked" from
/// "it looked and missed" — this is that discriminator, always present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LexState {
    /// The leg was built, produced a non-empty FTS MATCH, and ran. It may
    /// still have found nothing (then `legs.lexical`/`bm25` are `null` and the
    /// `null` is a real miss, not an absence of the leg).
    Ran,
    /// `plan.bm25_quota == 0`: the router gave the leg no quota, so nothing it
    /// returned could have entered the union. The `null`s say nothing about
    /// whether a lexical match exists.
    Skipped,
    /// The leg was built and consulted, but `store::fts_query` produced an
    /// empty MATCH because the query has no word characters (e.g. `"::"`).
    /// The leg looked and could not look for anything.
    EmptyQuery,
}

impl LexState {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            LexState::Ran => "ran",
            LexState::Skipped => "skipped",
            LexState::EmptyQuery => "empty_query",
        }
    }
}

/// The one place the three-way verdict is decided, so the emitted field cannot
/// drift from the leg that produced it. Order matters: a quota of 0 means the
/// leg was never consulted, whatever the query would have tokenized to.
pub(crate) fn lexical_state(plan: &route::Plan, fts_q: &str) -> LexState {
    if plan.bm25_quota == 0 {
        LexState::Skipped
    } else if fts_q.is_empty() {
        LexState::EmptyQuery
    } else {
        LexState::Ran
    }
}

pub(crate) struct QuickHit {
    pub path: String,
    pub line: u32,
    pub line_end: u32,
    /// 1-based rank of the chunk in the static leg, None when static missed it.
    pub leg_vec: Option<usize>,
    /// 1-based rank in the transient BM25 leg, or `None`. `None` is NOT "no
    /// lexical match": it also covers the leg never running (`Outcome::
    /// lexical_state == Skipped`, router quota 0) and a query with no FTS
    /// tokens (`EmptyQuery`). Only under `lexical_state == Ran` does `None`
    /// mean the leg ran and genuinely missed.
    pub leg_lex: Option<usize>,
    /// The DECIDING leg's cosine (rerank cosine in `static+rerank` mode,
    /// static cosine in `static-only`), None when no vector leg saw it.
    pub cosine: Option<f32>,
    /// Which model produced `cosine`: `"rerank"` (f2llm) | `"static"`
    /// (potion). Same key, two provenances — this field disambiguates so a
    /// model swap between modes cannot read as a relevance delta.
    pub cosine_source: &'static str,
    /// Transient-FTS5 bm25 (negated, higher = better). `None` under the same
    /// three conditions as `leg_lex` — read it with `Outcome::lexical_state`
    /// before concluding the leg missed.
    pub bm25: Option<f32>,
    /// RRF bookkeeping over the two candidate legs — DO NOT THRESHOLD (same
    /// caveat as `search`: a rank-1 single-leg hit scores below a mediocre
    /// both-legs hit by construction). Output order does not come from this.
    pub rrf: f32,
    /// The hit's body, cloned from the arena ONLY for the final ≤k results
    /// (k ≤ 100 × 2 KB — bounded by the output contract, not the tree).
    pub body: String,
}

pub(crate) struct Outcome {
    /// `"static+rerank"` | `"static-only"` (the latter for `--fast`, or when no
    /// semantic rerank backend exists — reranking with stub hash noise can
    /// only hurt, so it is skipped with a note).
    pub mode: &'static str,
    /// The judge that decided the order, by artifact identity; `None` when no
    /// rerank ran. `mode` says a rerank ran; this says WHAT ran it.
    pub judge: Option<String>,
    /// The window locator that touched the order, `None` when `--locator off`.
    /// Emitted because a changed ORDER with no field naming the cause is exactly
    /// the kind of unattributable delta `cosine_source` exists to prevent.
    pub locator: Option<&'static str>,
    pub est_seconds: f64,
    pub files: usize,
    pub suppressed_same_file: usize,
    pub results: Vec<QuickHit>,
    pub stats: FileStats,
    pub timings: QuickTimings,
    /// The run-level verdict on the lexical leg, emitted beside every hit's
    /// `legs.lexical` / `bm25` so those `null`s are interpretable.
    pub lexical_state: LexState,
}

impl std::fmt::Debug for Outcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Outcome")
            .field("mode", &self.mode)
            .field("judge", &self.judge)
            .field("files", &self.files)
            .field("results", &self.results.len())
            .field("est_seconds", &self.est_seconds)
            .finish()
    }
}

/// Strict per-file cap: walk the list in rank order, keep at most `cap` rows
/// per path, and **drop the rest — no backfill**. Returns (selected, dropped),
/// where `dropped` is the count reported as `suppressed_same_file`.
///
/// **Why `quick` uses this and `search` keeps `search::per_file_cap`.** They
/// answer different questions. `search` ranks chunks of a persistent index and
/// promises `k` rows; `per_file_cap`'s backfill restores rows so recall never
/// drops — correct there, because the caller asked for `k` and a distinct-file
/// row is a recall guarantee. `quick` ranks chunks of a tree the caller has
/// never seen and wants DISTINCT ANSWERS: a row it drops is a duplicate chunk
/// of a file already in the list, so backfilling it spends a top-k slot on the
/// same file the caller just read. Measured on the CoREB 1744-doc corpus: 71 of
/// 1123 queries had one doc id at two ranks inside a single top-10
/// (`code_v202601_00015` at ranks 4 and 7) because one file's 2–3 chunks each
/// took a slot — exactly the distinct answers backfill pushes out.
/// `cap == 0` disables the cap (identity), matching `per_file_cap`.
fn cap_paths(
    fused: &[search::FusedHit],
    path_of: impl Fn(i64) -> Option<String>,
    cap: usize,
) -> (Vec<search::FusedHit>, usize) {
    if cap == 0 {
        return (fused.to_vec(), 0);
    }
    let mut per_path: HashMap<String, usize> = HashMap::new();
    let mut kept = Vec::with_capacity(fused.len());
    let mut suppressed = 0usize;
    for hit in fused {
        let Some(p) = path_of(hit.id) else {
            // Unknown path: keep the row (an unmappable id is an error the
            // caller surfaces separately) but never let it block the cap —
            // the same rule as `search::per_file_cap`.
            kept.push(*hit);
            continue;
        };
        let c = per_path.entry(p).or_insert(0);
        if *c < cap {
            *c += 1;
            kept.push(*hit);
        } else {
            // Dropped for good: no overflow list, no backfill (see the docs
            // above — a backfilled duplicate is the bug this exists to fix).
            suppressed += 1;
        }
    }
    (kept, suppressed)
}

fn dot(a: &[f32], b: &[f32]) -> Result<f32> {
    anyhow::ensure!(
        a.len() == b.len(),
        "vector width mismatch {} != {}",
        a.len(),
        b.len()
    );
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum())
}

/// Unit-normalize in place; the graph already L2-normalizes, this is the
/// belt-and-braces that keeps a NaN/zero query from poisoning every cosine.
fn normalize(v: &mut [f32]) {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

/// `slice_words(body, n)` — the rerank unit. `n == 0` means the whole chunk
/// (no slicing): the candidate text handed to the embedder is then the full
/// chunk body. A positive `n` keeps the first `n` whitespace-separated words.
///
/// NOTE: this string REACHES THE EMBEDDER (rerank slices are embedded), so
/// `--rerank-slice-words` is an input-shape knob in the same class as
/// `--chunk-max-chars`. It is deliberately NOT in `ceremony::document_digest`
/// because `quick` is a no-index, read-only path: the slice feeds a transient
/// in-memory `embed_batch` and is never persisted, so there is no cache key
/// for a change to miss (the daemon holds no per-text cache across requests —
/// `daemon/mod.rs`). The digest exists to invalidate the `index` side, where a
/// change to embedded text MUST re-embed; if a future change ever persists a
/// rerank slice, this knob must move into `document_digest`.
pub(crate) fn slice_words(body: &str, words: usize) -> String {
    if words == 0 {
        return body.to_string();
    }
    body.split_whitespace()
        .take(words)
        .collect::<Vec<&str>>()
        .join(" ")
}

pub(crate) fn run(opts: &QuickOptions<'_>) -> Result<Outcome> {
    let t_total = std::time::Instant::now();
    let mut timings = QuickTimings::default();
    if opts.query.trim().is_empty() {
        bail!("empty query — provide search terms");
    }
    let target = canonical(opts.target)?;
    // The census/budget gate needs only the two shape-INDEPENDENT knobs: the
    // static-depth routing rule depends on the real chunk count, which pass 2
    // produces, so the plan is built after chunking (see below). `union_cap`
    // and `rerank` are resolved here from the overrides exactly as the router
    // would, so the budget projection is unchanged.
    let gate_union_cap = opts.overrides.union_cap.unwrap_or(route::UNION_CAP);
    let gate_rerank = !opts.fast;

    // ---- pass 1: census, nothing retained (memory model, module docs) --
    // Both guards fire DURING this walk. The census's FileStats is a
    // PROJECTION artifact: the user-facing `skipped` object is owned by pass
    // 2 alone. Pass 2 re-walks the same tree and re-classifies the same
    // files, so seeding its counters from pass 1 would double-count every
    // skip (measured: one NUL file reported `binary:2`). Each counter is
    // counted exactly once, by the pass that actually reads the bodies.
    let t = std::time::Instant::now();
    let probe = census(
        &target,
        opts.no_ignore,
        opts.budget_s,
        opts.max_bytes,
        gate_rerank,
        gate_union_cap,
    )?;
    if probe.files == 0 {
        bail!(
            "no text to search: {} files, {} binary, {} >32MB, {} non-utf8, {} failed",
            probe.stats.seen,
            probe.stats.binary,
            probe.stats.too_big,
            probe.stats.non_utf8,
            probe.stats.failed
        );
    }
    // Projection for the refusal GATE only (it must include the rerank to
    // refuse honestly). The emitted `est_seconds` is recomputed below from
    // the work actually done, after backend selection is known.

    // ---- pass 2: retain + chunk (only past both gates) ------------------
    let mut stats = FileStats::default(); // owns the user-facing skip counts
    let (chunks, arena) = retain_tree(&target, opts.no_ignore, &mut stats)?;
    timings.walk = t.elapsed().as_millis() as u64;
    anyhow::ensure!(
        !chunks.is_empty(),
        "no text chunks survived the read pass ({} files walked, {} failed)",
        probe.files,
        stats.failed
    );

    // ---- the plan, now that the REAL chunk count is known ----------------
    // `plan_with` routes NL queries to the deeper static pool only when the
    // corpus is large enough that widening cannot displace the BM25 leg; the
    // threshold needs `chunks.len()`, not the pass-1 byte projection (see
    // `route::nl_deep_enough`, which cites the depth-gate measurement).
    let plan = route::plan_with(opts.query, opts.fast, &opts.overrides, chunks.len());

    // ---- static filter (potion) -----------------------------------------
    // The tokenizer needs owned Strings, but building ONE page of ≤64 bodies
    // at a time (not a corpus-sized clone) keeps the single-copy property:
    // at any instant the process holds the arena + ≤64 chunk bodies.
    let t = std::time::Instant::now();
    let mut potion = potion::PotionEmbedder::open()?;
    let mut qv = potion.embed_query(opts.query)?;
    normalize(&mut qv);
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(chunks.len());
    let mut idx = 0usize;
    while idx < chunks.len() {
        let page_end = (idx + potion::POTION_BATCH_ROWS).min(chunks.len());
        let bodies: Vec<String> = chunks[idx..page_end]
            .iter()
            .map(|c| chunk_body(&arena, c).to_string())
            .collect();
        let vecs = potion.embed_batch(&bodies)?;
        for (slot, v) in vecs.iter().enumerate() {
            scored.push((idx + slot, dot(v, &qv)?));
        }
        idx = page_end;
    }
    let d = plan.static_depth.min(scored.len());
    scored.select_nth_unstable_by(d.saturating_sub(1), |a, b| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    });
    scored.truncate(d);
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0)) // deterministic tie-break
    });
    // leg ids are chunk-idx+1, matching the transient FTS rowids below.
    let static_hits: Vec<(i64, f32)> = scored.iter().map(|(i, s)| (*i as i64 + 1, *s)).collect();
    timings.static_ms = t.elapsed().as_millis() as u64;

    // ---- transient BM25 leg (in-memory FTS5, discarded at exit) ----------
    let t = std::time::Instant::now();
    let index = fts::TransientFts::build(&chunks, &arena)?;
    let fts_q = store::fts_query(opts.query);
    // The three-way verdict is decided HERE, from the same two values that
    // decide whether the leg could contribute anything: the router's quota and
    // the sanitized MATCH. Computed before the query so the report describes
    // the leg that actually ran (see `lexical_state` for the ordering rule).
    let lexical_state = lexical_state(&plan, &fts_q);
    let bm25_hits: Vec<(i64, f32)> = index
        .hits(&fts_q, plan.bm25_quota)?
        .into_iter()
        .map(|(i, s)| (i as i64 + 1, s))
        .collect();
    timings.fts = t.elapsed().as_millis() as u64;
    drop(index); // explicit: the whole leg is throwaway by contract

    // ---- union with per-leg quotas (NOT fused-then-cut) -------------------
    let mut seen = std::collections::HashSet::new();
    let mut order: Vec<usize> = Vec::with_capacity(plan.union_cap);
    for (id, _) in &static_hits {
        let i = *id as usize - 1;
        if seen.insert(i) {
            order.push(i);
        }
    }
    for (id, _) in &bm25_hits {
        let i = *id as usize - 1;
        if seen.insert(i) && order.len() < plan.union_cap {
            order.push(i);
        }
    }
    order.truncate(plan.union_cap);

    // RRF bookkeeping over the candidate legs (search's definition, reused
    // verbatim) — REPORTED for parser parity but never used to order output:
    // quick's order comes from the deciding leg's score (rerank cosine, or
    // static cosine under --fast). Only the id->hit map is consumed below;
    // the returned list's order is not, so it is deliberately not sorted
    // (the previous sort_by here ordered a list nobody iterated).
    let fused = search::rrf_weighted(&static_hits, &bm25_hits, chunks.len().max(1), 1.0, 1.0);
    let rrf_of: HashMap<i64, search::FusedHit> = fused.iter().map(|h| (h.id, *h)).collect();
    let bm25_of: HashMap<i64, f32> = bm25_hits.iter().copied().collect();

    // ---- stage 2: the JUDGE over slices, ONE batched call ----------------
    //
    // Two arms behind one trait (`crate::judge`): hs1, a cross-encoder that
    // emits one logit per (query, slice), and the embedder + cosine it
    // replaced (kept as the rollback). Both take the WHOLE candidate set in
    // one call — over the daemon each call is a socket round trip, so 28
    // per-slice calls would turn the ~6 ms warm win into 28 round trips.
    let rerank = if plan.rerank {
        rerank::stage(opts, &arena, &chunks, order.clone(), &mut timings)?
    } else {
        rerank::Rerank::default()
    };
    let rerank_score = rerank.rerank_score;
    if !rerank.order.is_empty() {
        order = rerank.order;
    }
    let mode = rerank.mode;
    let judge_name = rerank.judge_name;
    let judge_source = rerank.judge_source;
    // est_seconds describes the work THIS run decided to do: recomputed
    // from the actual mode, not the pre-selection plan. A stub rerank
    // backend skips the rerank (mode stays static-only) — keeping the plan's
    // flat ~1.5 s rerank term in the output would describe work that never
    // ran (measured before this fix: stub run reported est_seconds=1.5).
    let est = route::projected_seconds(probe.est_chunks, mode == "static+rerank", plan.union_cap);

    // ---- strict per-file cap on the FINAL order, then truncate to k -------
    // `cap_paths` is STRICT (at most one row per path, later rows DROPPED, no
    // backfill) — unlike `search`'s `per_file_cap`, which backfills so recall
    // never drops. See the function's docs for why the two paths differ.
    let hits_final: Vec<search::FusedHit> = order
        .iter()
        .map(|&i| {
            let id = i as i64 + 1;
            rrf_of.get(&id).copied().unwrap_or(search::FusedHit {
                id,
                rrf: 0.0,
                leg_vec: None,
                leg_lex: None,
            })
        })
        .collect();
    let static_of: HashMap<i64, f32> = static_hits.iter().copied().collect();
    let (kept, suppressed_same_file) = cap_paths(
        &hits_final,
        |id| chunks.get((id - 1) as usize).map(|c| c.path.clone()),
        opts.per_file,
    );

    let mut results = Vec::with_capacity(opts.k.min(kept.len()));
    for hit in kept.iter().take(opts.k) {
        let i = (hit.id - 1) as usize;
        let c = &chunks[i];
        let reranked = rerank_score.get(&i).copied();
        let cosine = reranked.or_else(|| static_of.get(&hit.id).copied());
        // Provenance for `cosine` under the same key: `static+rerank` emits
        // the JUDGE's score (an hs1 logit by default, a cosine under
        // `--judge embedder`), `static-only` the potion static cosine. A
        // model swap must never read as a relevance delta between runs, and
        // a logit must never be read as a cosine — hence two names.
        let cosine_source = if reranked.is_some() {
            judge_source.unwrap_or("rerank")
        } else {
            "static"
        };
        results.push(QuickHit {
            path: c.path.clone(),
            line: c.line,
            line_end: c.line_end,
            leg_vec: hit.leg_vec,
            leg_lex: hit.leg_lex,
            cosine,
            cosine_source,
            bm25: bm25_of.get(&hit.id).copied(),
            rrf: hit.rrf,
            body: chunk_body(&arena, c).to_string(),
        });
    }
    let files: usize = results
        .iter()
        .map(|r| r.path.as_str())
        .collect::<std::collections::HashSet<_>>()
        .len();
    timings.total = t_total.elapsed().as_millis() as u64;
    Ok(Outcome {
        mode,
        judge: judge_name,
        locator: (opts.locator != LocatorMode::Off).then(|| opts.locator.as_str()),
        est_seconds: est,
        files,
        suppressed_same_file,
        results,
        stats,
        timings,
        lexical_state,
    })
}
