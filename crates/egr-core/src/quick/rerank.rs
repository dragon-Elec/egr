//! The `quick` rerank stage (the judge), lifted out of `mod.rs` for the 35 KB
//! file cap. Behaviour is unchanged by the move: same operations, same order,
//! same comments. The seam is "anything that needs the judge" — `mod.rs` keeps
//! the static legs, the per-file cap and rendering.
//!
//! One addition over the pre-split code: the locator pass runs BEFORE judging
//! (see `locator`), because under `--locator pick` it decides which TEXT each
//! windowed candidate is judged on, and under `--locator maxsim-rrf` its static
//! leg is fused with the judge order afterwards.

use anyhow::Result;
use std::collections::HashMap;

use super::locator;
use super::{LocatorMode, QuickChunk, QuickOptions, QuickTimings, chunk_body, limits, slice_words};

/// What the stage produced, for `mod.rs` to fold into the output.
pub(crate) struct Rerank {
    /// New candidate order (judge order, or its RRF fusion with the locator).
    /// Empty when no rerank ran — `mod.rs` keeps the incoming order then.
    pub order: Vec<usize>,
    pub rerank_score: HashMap<usize, f32>,
    pub mode: &'static str,
    pub judge_name: Option<String>,
    pub judge_source: Option<&'static str>,
}

impl Default for Rerank {
    /// The no-op value MUST carry `mode: "static-only"`: `Rerank::default()` is
    /// what `mod.rs` uses when `plan.rerank` is false, and a bare
    /// `#[derive(Default)]` leaves `&'static str` as `""` — which shipped an
    /// empty `mode` in the JSON and broke three tests (`fast_mode_is_static_only`
    /// among them). Measured before the fix: `mode: ""` where `"static-only"`
    /// belongs. The empty string is never a legal mode here, so this is not a
    /// cosmetic default.
    fn default() -> Self {
        Self {
            order: Vec::new(),
            rerank_score: HashMap::new(),
            mode: "static-only",
            judge_name: None,
            judge_source: None,
        }
    }
}

pub(crate) fn stage(
    opts: &QuickOptions<'_>,
    arena: &str,
    chunks: &[QuickChunk],
    mut order: Vec<usize>,
    timings: &mut QuickTimings,
) -> Result<Rerank> {
    let t = std::time::Instant::now();
    let mut judge = crate::judge::open_with(opts.judge, opts.judge_explicit)?;
    if !judge.semantic() {
        // A stub backend produces deterministic hash noise; judging by it can
        // only reorder away good static hits. Skip and say so — `mode` stays
        // honest (`static-only`) instead of claiming a rerank that never ran
        // on anything semantic. (hs1 is always semantic; this arm exists for
        // `--judge embedder` with EGR_EMBEDDER=stub.)
        crate::embedder::status_line(&format!(
            "note: judge is {} (no semantic model) — ranking by the static leg only",
            judge.name()
        ));
        return Ok(Rerank::default());
    }

    // Locator pass FIRST (static, no judge). Off skips it entirely, so today's
    // path is byte-identical; the table is never opened when the flag is off.
    let t_loc = std::time::Instant::now();
    let located = if opts.locator == LocatorMode::Off {
        locator::LocatorRun::default()
    } else {
        locator::run(opts, arena, chunks, &order)?
    };
    timings.locator = t_loc.elapsed().as_millis() as u64;

    // Judge text per slot. Three shapes, and the difference between the last
    // two is the whole point of `maxsim-rrf`:
    //   Off       head slice
    //   Pick      head slice, REPLACED by the located window when windowed
    //   MaxSimRrf head slice PLUS a second text (the located window) for every
    //             windowed candidate — the arm as measured. One batched call
    //             over both sets, so still a single daemon round trip.
    let mut slices: Vec<String> = order
        .iter()
        .enumerate()
        .map(
            |(slot, &i)| match (opts.locator, located.pick_text.get(slot)) {
                (LocatorMode::Pick, Some(Some(t))) => t.clone(),
                _ => slice_words(chunk_body(arena, &chunks[i]), opts.rerank_slice_words),
            },
        )
        .collect();
    // (chunk id, index in `slices`) for each located window judged as a SECOND
    // text. The 1.36x cost of `maxsim-rrf` lives exactly here.
    //
    // The first element is the CHUNK ID (`order[slot]`), captured HERE — before
    // the judge sort at the end of this function permutes `order`. It used to be
    // the slot, which `locator::fuse_judged` then read back by post-sort
    // position: two different coordinate systems, so after any reorder every
    // candidate was credited with a different candidate's window score.
    let mut second: Vec<(usize, usize)> = Vec::new();
    if opts.locator == LocatorMode::MaxSimRrf {
        for (slot, pick) in located.pick_text.iter().enumerate() {
            if let Some(t) = pick {
                second.push((order[slot], slices.len()));
                slices.push(t.clone());
            }
        }
    }
    let pairs: Vec<crate::judge::Pair<'_>> = order
        .iter()
        .enumerate()
        .map(|(slot, &i)| crate::judge::Pair {
            query: opts.query,
            path: &chunks[i].path,
            body: &slices[slot],
        })
        .chain(second.iter().map(|&(chunk_id, idx)| crate::judge::Pair {
            query: opts.query,
            path: &chunks[chunk_id].path,
            body: &slices[idx],
        }))
        .collect();

    // §9.8: the rerank leg scores the query plus every slice in ONE call, so it
    // can lose text exactly like `search` can — and it did: a 9014-token query
    // was cut to 2048 and reranked at exit 0 as if the caller had typed the
    // whole thing (measured, `egr quick` with a 3000-char CJK-Extension-B
    // query). The label names both possible offenders: a slice is
    // `slice_words(body, 110)`, short for space-separated text but the WHOLE
    // chunk for a script that has no spaces.
    let since = judge.truncated().count;
    let t_score = std::time::Instant::now();
    let scores = judge.score(&pairs)?;
    timings.judge = t_score.elapsed().as_millis() as u64;
    limits::enforce_truncated(
        judge.truncated(),
        since,
        judge.name(),
        judge.via_daemon(),
        Some("the query or a rerank slice".to_string()),
    )?;
    // `scores` is one per PAIR, and `maxsim-rrf` sends a second text for every
    // windowed candidate, so the old `== order.len()` check is wrong for that
    // arm (it caught itself: "returned 50 scores for 25 candidates"). Assert on
    // the pair count, which is what was actually submitted.
    anyhow::ensure!(
        scores.len() == pairs.len(),
        "judge `{}` returned {} scores for {} pairs ({} candidates)",
        judge.name(),
        scores.len(),
        pairs.len(),
        order.len()
    );
    let mut rerank_score: HashMap<usize, f32> = HashMap::new();
    for (slot, &i) in order.iter().enumerate() {
        rerank_score.insert(i, scores[slot]);
    }
    timings.judge_pairs += pairs.len();

    // Output order = the judge's score, descending. Stable tie-break on the
    // candidate order the legs produced (sort_by is stable, and `order` is
    // already the deterministic static∪bm25 order).
    order.sort_by(|&a, &b| {
        rerank_score[&b]
            .partial_cmp(&rerank_score[&a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // `maxsim-rrf`: fuse the head-slice order with the LOCATED-WINDOW JUDGE
    // order. Both legs are judge outputs — that is what the measured 46/48 arm
    // actually did. Fusing the raw static MaxSim score instead measured top1
    // 27 / found 44 and is NOT what this flag ships (see the correction in
    // bench/window-locator-hs1/REPORT_EQUALN.md).
    if opts.locator == LocatorMode::MaxSimRrf && !second.is_empty() {
        // Keyed by CHUNK ID, which `second` captured before the sort above.
        // `fuse_judged` looks it up the same way; keying by position here is
        // only correct when the judge is the identity permutation, i.e. never.
        let mut window_score: HashMap<usize, f32> = HashMap::new();
        for (k, &(chunk_id, _)) in second.iter().enumerate() {
            window_score.insert(chunk_id, scores[order.len() + k]);
        }
        crate::embedder::status_line(&format!(
            "locator: fusing {} judge order with {} located-window scores",
            order.len(),
            window_score.len()
        ));
        order = locator::fuse_judged(order, &window_score);
    }

    timings.rerank = t.elapsed().as_millis() as u64;
    timings.daemon = judge.daemon_ms();
    timings.judge_load = judge.load_ms();
    // Legacy alias, and it is still exactly what it always was: quick has no
    // index embedder, so this key has only ever meant "what THIS process paid
    // to open its rerank model". A daemon-served judge reports 0 here, which
    // is the truth — the session was opened by the daemon, not by us — and
    // `via_daemon` beside it says where the load actually happened. A
    // one-shot child reports 0 too (it is not a daemon, so `via_daemon` is
    // false), and its load is inside `timings.rerank` because that is when the
    // spawn happened. Do not "fix" the 0: it is the measurement this lane
    // exists to produce.
    timings.embedder_load = timings.judge_load;
    let load = judge.load();
    timings.session_load = load.session_load_ms;
    timings.tokenizer_load = load.tokenizer_load_ms;
    timings.via_daemon = judge.via_daemon();

    Ok(Rerank {
        order,
        rerank_score,
        mode: "static+rerank",
        judge_name: Some(judge.name().to_string()),
        judge_source: Some(judge.source()),
    })
}
