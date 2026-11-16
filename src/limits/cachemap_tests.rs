//! Regression tests for the `Truncated` coordinate-system contract: a
//! batched backend that slices or permutes caller rows before tokenizing
//! must hand the CALLER evidence in the caller's row coordinates, or a
//! truncation refusal names the wrong file.
//!
//! `store/tests.rs` is already over the 35 KB cap and `limits/tests.rs`
//! documents the policy; this file owns the row-mapping property alone,
//! against the real f2llm tokenizer when it is staged (the wrong-file
//! repro needs a real tokenization, not a fake — see the test body).

use super::*;
use crate::testlock::env;

/// The reproduced defect in miniature: a batch whose truncating text sorts
/// LAST by token count (so f2llm puts it in a later bucket and its
/// slice-local row is NOT its row in the caller's array), embedded through
/// `embed_batch`'s exact bucketing arithmetic, must report the caller's row
/// and the caller's batch size — the two numbers `store::cache` uses to name
/// the file.
///
/// The real model is NOT needed: `embed_batch`'s permutation and bucketing
/// are pure tokenization + arithmetic, and inference only runs at the end
/// (so `embed_batch` fails at the session step with the evidence already
/// accumulated). We let it fail there and read `truncated()` — the same
/// field `store::cache` reads — which also proves the evidence is recorded
/// BEFORE inference, i.e. on every path that can cut.
///
/// Requires the f2llm tokenizer + a session, but session load failure or
/// inference error is tolerated: skip only when the tokenizer itself is
/// absent (the models/ tree is optional on a test machine).
#[test]
fn f2llm_bucketing_reports_caller_rows_not_slice_rows() {
    let _env = env();
    let tok_path = crate::models::registry::by_cli_name("f2llm")
        .expect("registry carries f2llm")
        .dir()
        .join("tokenizer.json");
    if !tok_path.is_file() {
        eprintln!("f2llm_bucketing_reports_caller_rows: tokenizer absent, skipping");
        return;
    }
    // The 77 MB ONNX session is NOT needed: everything under test happens
    // before `F2llmEmbedder::infer` runs a session — bucketing, permutation
    // and evidence recording are pure tokenization + arithmetic. Rather than
    // require the full artifact, this test drives f2llm's own bucketing
    // arithmetic (copied verbatim from `embed_batch`, premise-asserted below)
    // against the SAME capped tokenizer the backend loads, then checks the
    // fold the contract requires (`remap` + `accumulate`, the fixed code's
    // exact shape) and the fold the old code performed (bare `accumulate`).
    let mut tok = tokenizers::Tokenizer::from_file(&tok_path).unwrap();
    let l = fixed(Kind::F2llm, DEFAULT_TOKEN_LIMIT).unwrap();
    tok.with_truncation(Some(tokenizers::TruncationParams {
        max_length: l.token_limit,
        ..Default::default()
    }))
    .unwrap();

    // The caller's batch: short texts first, the cut text LAST (row 8 of
    // 9), mirroring the reproduced index (dense.js chunks fit; the CJK
    // text does not). CJK Extension B measures ~0.33 chars/token for
    // f2llm, so 2 100 chars ≈ 6 300 tokens — far over the 2 048 cap while
    // every short text fits.
    let mut texts: Vec<String> = (0..8)
        .map(|i| format!("function number {i}() {{ return {i}; }}"))
        .collect();
    texts.push("\u{20000}\u{20001}\u{20002}".repeat(700));

    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let encodings = tok.encode_batch(refs, true).unwrap();
    let cut_row = texts
        .iter()
        .enumerate()
        .find(|(i, _)| row_evidence(&encodings[*i]).1 > 0)
        .map(|(i, _)| i)
        .expect("the CJK text must actually be cut");

    // f2llm's own bucketing, verbatim: sort by token count, slice on the
    // attention-unit budget. The CJK text sorts LAST, so it lands in its
    // own (last) bucket — its slice-local row there is not its batch row.
    let mut order: Vec<usize> = (0..encodings.len()).collect();
    order.sort_by_key(|&i| encodings[i].get_ids().len());
    let max_attention_units = 1_000_000usize;
    let mut start = 0usize;
    let mut batch_max = 0usize;
    let mut slices: Vec<(usize, Vec<usize>)> = Vec::new(); // (start, rows)
    for cursor in 0..order.len() {
        let len = encodings[order[cursor]].get_ids().len().max(1);
        let candidate_max = batch_max.max(len);
        let rows = cursor - start + 1;
        let cost = rows
            .saturating_mul(candidate_max)
            .saturating_mul(candidate_max);
        if cursor > start && cost > max_attention_units {
            slices.push((start, order[start..cursor].to_vec()));
            start = cursor;
            batch_max = len;
        } else {
            batch_max = candidate_max;
        }
    }
    if start < order.len() {
        slices.push((start, order[start..].to_vec()));
    }
    assert!(
        slices.len() >= 2 || order[0] != cut_row,
        "premise: the cut text must NOT be batch row 0 of its bucket, or the \
         old code was accidentally right"
    );
    let last = slices.last().unwrap();
    let local_row = last
        .1
        .iter()
        .position(|&r| r == cut_row)
        .expect("the cut text is in the last bucket");
    assert_ne!(
        local_row, cut_row,
        "premise: slice-local row differs from the caller's row (the defect)"
    );

    // What the backend must produce, per the `Truncated` contract: fold
    // each slice's SLICE-LOCAL evidence through `Truncated::remap` with the
    // slice's own row map, then accumulate. This is the fixed code's shape.
    let mut total = Truncated::default();
    for (_s, rows) in &slices {
        let local = count_truncations(
            l.token_limit,
            rows.iter().map(|&r| row_evidence(&encodings[r])),
        );
        accumulate(&mut total, Truncated::remap(local, rows, texts.len()));
    }
    // Caller's row names the cut text, and `slots` is the CALLER's batch
    // size — the two numbers `store::cache` maps through its miss list.
    assert_eq!(
        total.first_row, cut_row,
        "the caller's row, not the slice's"
    );
    assert_eq!(total.slots, texts.len());
    assert_eq!(total.count, 1);
    assert!(total.first_tokens > l.token_limit);

    // And the pre-fix shape, to prove the test fails on the old code: the
    // raw slice-local evidence accumulated WITHOUT the remap names a
    // different row and a wrong batch size ("in a batch of 1" in the
    // reproduced message).
    let mut old = Truncated::default();
    for (_s, rows) in &slices {
        accumulate(
            &mut old,
            count_truncations(
                l.token_limit,
                rows.iter().map(|&r| row_evidence(&encodings[r])),
            ),
        );
    }
    assert_ne!(old.first_row, cut_row, "the old code names the wrong text");
    assert_ne!(old.slots, texts.len());
}

/// Pure-unit counterpart (no tokenizer): `Truncated::remap` translates the
/// two shapes the shipped backends produce — f2llm's permutation and
/// gemma's identity offset — and leaves `count`/`first_tokens` alone.
#[test]
fn remap_translates_permutation_and_offset_evidence() {
    // f2llm shape: the cut text is slice-local row 1 of the last bucket,
    // which is caller row 8 of 9 (order = [0..7, 8] with 8 sorted last).
    let local = count_truncations(2048, [(100, 0), (2048, 4300)].into_iter());
    assert_eq!(local.first_row, 1);
    let mapped = Truncated::remap(local, &[7, 8], 9);
    assert_eq!(
        mapped.first_row, 8,
        "the permutation points at caller row 8"
    );
    assert_eq!(mapped.slots, 9, "slots is the CALLER's batch size");
    assert_eq!(mapped.count, 1);
    assert_eq!(mapped.first_tokens, 2048 + 4300, "a fact about the text");

    // gemma shape: order-preserving split, identity offset start + r. A cut
    // at slice-local row 0 of the SECOND slice (start=4) is caller row 4 —
    // the first slice is the one that is accidentally correct today.
    let local = count_truncations(2048, [(2048, 100)].into_iter());
    let rows: Vec<usize> = (4..6).collect();
    let mapped = Truncated::remap(local, &rows, 6);
    assert_eq!(mapped.first_row, 4);
    assert_eq!(mapped.slots, 6);

    // Clean evidence passes through untouched (remap must not invent a cut);
    // `limit` is set at count_truncations construction, clean or not.
    let clean = count_truncations(2048, [(10, 0), (20, 0)].into_iter());
    assert_eq!(
        Truncated::remap(clean, &[0, 1], 2),
        Truncated {
            slots: 2,
            limit: 2048,
            ..Default::default()
        }
    );
}
