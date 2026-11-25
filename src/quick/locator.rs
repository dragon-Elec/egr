//! Per-token MaxSim locator over the potion table — the window picker that
//! `quick`'s rerank stage can use to rank candidates by a second signal.
//!
//! # Why this reads the ONNX file directly
//!
//! The shipped potion graph exposes ONE pooled `embeddings` output. `ort`
//! cannot hand back an undeclared tensor (`inference_session.cc` gates output
//! names on `graph.output`), so per-token vectors are unreachable through the
//! session. The table they come from is an *initializer* — 63,457 x 256 uint8
//! inside `model_int8.onnx` — so this module walks the protobuf and dequantizes
//! rows itself, exactly as the python probe that validated the math
//! (`bench/window-locator/potion_static.py`) does.
//!
//! Hand-rolled protobuf follows `src/infer/safetensors.rs` and `src/proto.rs`
//! precedent: no new dependency. We parse only `ModelProto.graph` (field 7)
//! and, inside it, `GraphProto.initializer` (field 5) looking for three names.
//!
//! # The math (verified against ORT at cosine 1.000000000)
//!
//! ```text
//! D[j] = normalize((q[j] - 126) * 0.04673713)      # per-token row, L2
//! Q[i] = normalize((q[i] - 126) * 0.04673713)      # same table, query side
//! score(window) = mean_i  max_{j in window}  Q[i] . D[j]
//! ```
//!
//! `norm + 1e-32`, never a bare divide — an all-unknown window must score 0,
//! not NaN (constraint 6; the same belt-and-braces as `quick::normalize`).
//! Unknown tokens (`id == 1`) are DROPPED before the matrix is built, which is
//! model2vec's reference semantics: the unk row is a real row of garbage values
//! and would otherwise score as if it meant something.
//!
//! # Memory
//!
//! The table is held as-read (16.2 MB of u8). Dequantizing the whole thing to
//! f32 would cost 65 MB for a corpus pass that only ever touches a few thousand
//! rows, so rows are dequantized on use into one window-sized buffer. This is
//! the AGENTS.md RAM rule applied to a table we already pay for once.
//!
//! # What this is NOT
//!
//! It is not an embedder and it does not touch the index: it produces a scalar
//! per window for RANKING rerank candidates. Nothing here reaches `vectors.bin`
//! or `model_id`.

use anyhow::{Context, Result, bail};
use std::path::Path;

/// Fixed by the export (the graph's own initializer).
pub(crate) const TABLE_ROWS: usize = 63_457;
pub(crate) const TABLE_DIM: usize = 256;
/// Dequant constants, asserted at load rather than assumed: if the artifact is
/// re-exported with different quantization, every score here is wrong and a
/// silent drift would look like a retrieval regression.
const EXPECTED_SCALE: f32 = 0.04673713;
const EXPECTED_ZERO: u8 = 126;
/// WordPiece `[UNK]`. Dropped before scoring (see module docs).
const UNK_ID: u32 = 1;
/// Window width and stride in TOKENS. 32/16 is the grid every bench lane used,
/// so a probe number and a shipped number describe the same windows.
pub(crate) const WINDOW_TOKENS: usize = 32;
pub(crate) const WINDOW_STRIDE: usize = 16;

pub(crate) struct MaxSimTable {
    /// Raw uint8 table, row-major `[TABLE_ROWS, TABLE_DIM]`, as it sits in the file.
    raw: Vec<u8>,
    scale: f32,
    zero: u8,
}

impl MaxSimTable {
    /// Parse `model_int8.onnx` and take the three quantization initializers.
    ///
    /// Reads the whole 16 MB file: the initializer's `raw_data` is inside the
    /// protobuf, so there is no offset to seek to without a full parse. 16 MB
    /// resident is the price of per-token access; the alternative (65 MB of
    /// f32) is worse and nothing else halves it.
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("read potion model {}", path.display()))?;
        let graph = field_bytes(&bytes, 7).with_context(|| {
            format!(
                "{}: no ModelProto.graph — is this an ONNX model?",
                path.display()
            )
        })?;
        let mut table: Option<&[u8]> = None;
        let mut scale: Option<f32> = None;
        let mut zero: Option<u8> = None;
        let mut n_init = 0usize;
        for (fn_, wt, val) in Fields::new(graph) {
            // GraphProto.initializer: length-delimited, one TensorProto each.
            let val = if fn_ == 5 && wt == 2 {
                match val {
                    Payload::Bytes(b) => b,
                    Payload::Varint(_) => continue,
                }
            } else {
                continue;
            };
            n_init += 1;
            let name = match field_bytes(val, 8) {
                Some(n) => String::from_utf8_lossy(n).into_owned(),
                None => continue,
            };
            match name.as_str() {
                "embedding_quantized" => {
                    // dims (field 1, repeated varint) must be [63457, 256] and
                    // raw_data (field 9) must be exactly rows*dim bytes; a
                    // truncated read would score garbage for the tail rows.
                    let mut dims = Vec::new();
                    for (dfn, dwt, dv) in Fields::new(val) {
                        if let (1, 0, Payload::Varint(v)) = (dfn, dwt, dv) {
                            dims.push(v as usize);
                        }
                    }
                    if dims != [TABLE_ROWS, TABLE_DIM] {
                        bail!(
                            "potion table dims {dims:?} != [{TABLE_ROWS}, {TABLE_DIM}] — \
                             the artifact is not the one this locator was validated against"
                        );
                    }
                    let raw = field_bytes(val, 9).context(
                        "embedding_quantized has no raw_data — external-data exports are \
                         not supported here",
                    )?;
                    let want = TABLE_ROWS * TABLE_DIM;
                    if raw.len() != want {
                        bail!(
                            "embedding_quantized raw_data is {} bytes, expected {want} \
                             ({TABLE_ROWS} x {TABLE_DIM} u8)",
                            raw.len()
                        );
                    }
                    table = Some(raw);
                }
                "embedding_scale" => {
                    // float_data arrives packed (field 4, wire type 2).
                    let fd = field_bytes(val, 4).context("embedding_scale without float_data")?;
                    if fd.len() != 4 {
                        bail!("embedding_scale is {} bytes, expected 4", fd.len());
                    }
                    scale = Some(f32::from_le_bytes([fd[0], fd[1], fd[2], fd[3]]));
                }
                "embedding_zero_point" => {
                    // Declared data_type 2 (uint8) but stored in int32_data
                    // (field 5) as a single byte in this export.
                    let zd =
                        field_bytes(val, 5).context("embedding_zero_point without int32_data")?;
                    if zd.len() != 1 {
                        bail!("embedding_zero_point is {} bytes, expected 1", zd.len());
                    }
                    zero = Some(zd[0]);
                }
                _ => {}
            }
        }
        if n_init != 3 {
            bail!(
                "potion model has {n_init} initializers, expected the 3-initializer \
                 dynamic-int8 export (embedding_quantized/scale/zero_point)"
            );
        }
        let scale = scale.context("embedding_scale missing")?;
        let zero = zero.context("embedding_zero_point missing")?;
        if (scale - EXPECTED_SCALE).abs() > 1e-9 || zero != EXPECTED_ZERO {
            bail!(
                "potion dequant constants drifted: scale={scale} zero={zero}, expected \
                 {EXPECTED_SCALE}/{EXPECTED_ZERO} — every MaxSim score would be wrong, and \
                 silently so"
            );
        }
        Ok(Self {
            raw: table.context("embedding_quantized missing")?.to_vec(),
            scale,
            zero,
        })
    }

    /// Test-only access to one dequantized row, for the numerics gate.
    ///
    /// `#[cfg(test)]` rather than `pub(crate)`: production code must reach the
    /// table only through `best_window`, so there is exactly one arithmetic
    /// path that can drift from the reference.
    #[cfg(test)]
    pub(crate) fn row_into_for_test(&self, id: u32, out: &mut [f32; TABLE_DIM]) {
        // SAFETY: the gate passes ids read from this artifact's own table.
        unsafe { self.row_into(id, out) }
    }

    /// Test-only RAW dequantization of one row: `(q - zero) * scale`, NO L2.
    ///
    /// The graph's own arithmetic is mean(raw rows) then ONE ReduceL2, so the
    /// table gate needs the unnormalised row; [`Self::row_into_for_test`]
    /// normalises per row for MaxSim, which is a different statistic.
    #[cfg(test)]
    pub(crate) fn raw_row_for_test(&self, id: u32, out: &mut [f32; TABLE_DIM]) {
        if (id as usize) >= TABLE_ROWS {
            out.fill(0.0);
            return;
        }
        let base = id as usize * TABLE_DIM;
        let zero = f32::from(self.zero);
        for (k, slot) in out.iter_mut().enumerate() {
            // Cast BEFORE subtracting — see `row_into`.
            *slot = (f32::from(self.raw[base + k]) - zero) * self.scale;
        }
    }

    /// Resident bytes: the u8 table only (no f32 twin).
    pub(crate) fn resident_bytes(&self) -> usize {
        self.raw.len()
    }

    /// Dequantize and L2-normalize one token row into `out`.
    unsafe fn row_into(&self, id: u32, out: &mut [f32; TABLE_DIM]) {
        // SAFETY: `open` asserted raw.len() == TABLE_ROWS*TABLE_DIM and `id` is
        // a token id from this artifact's own vocabulary; callers clamp to
        // TABLE_ROWS. The guard below turns any violation into a zero row
        // rather than a read past the buffer.
        if (id as usize) >= TABLE_ROWS {
            out.fill(0.0);
            return;
        }
        let base = id as usize * TABLE_DIM;
        let mut acc = 0f32;
        // CAST BEFORE SUBTRACTING. `u8 - u8` underflows for every byte below
        // the zero point and WRAPS in a release build (104 - 126 == 234), which
        // turns every negative weight positive. The numerics gate caught this
        // as max_abs_diff 0.636 on 100 rows; the fix is the cast, not the gate.
        let zero = f32::from(self.zero);
        for (k, slot) in out.iter_mut().enumerate() {
            let v = (f32::from(self.raw[base + k]) - zero) * self.scale;
            *slot = v;
            acc += v * v;
        }
        let n = acc.sqrt() + 1e-32;
        for slot in out.iter_mut() {
            *slot /= n;
        }
    }

    /// Encode `text`, drop unknown tokens, return the ids.
    ///
    /// The tokenizer MUST have truncation disabled by the caller: potion's
    /// `tokenizer.json` ships `max_length=512` and silently capping here would
    /// make the locator blind past token 512 on exactly the long chunks it
    /// exists for (the trap two bench lanes hit). `tokenizers 0.22` has no
    /// `no_truncation()` builder; `with_truncation(None)` is that.
    pub(crate) fn encode_kept(tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>> {
        let enc = tok
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenize for locator: {e}"))?;
        let ids = enc.get_ids();
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            if id != UNK_ID {
                out.push(id);
            }
        }
        Ok(out)
    }

    /// Best window score for one (query ids, doc ids) pair.
    ///
    /// `mean_i max_{j in window} cos(q_i, d_j)` over `WINDOW_TOKENS`-token
    /// windows at `WINDOW_STRIDE`. A doc shorter than one window is a single
    /// window over the whole doc — which is what makes the leg equal-N: every
    /// candidate contributes exactly one score.
    pub(crate) fn best_window(&self, q_ids: &[u32], d_ids: &[u32]) -> f32 {
        self.best_window_at(q_ids, d_ids).0
    }

    /// `(score, window_start_token)` — the start index is returned rather than
    /// recomputed by the caller, because two loops over the same grid that
    /// disagree is exactly the kind of silent drift this module is trying not
    /// to have.
    pub(crate) fn best_window_at(&self, q_ids: &[u32], d_ids: &[u32]) -> (f32, usize) {
        if q_ids.is_empty() || d_ids.is_empty() {
            return (0.0, 0);
        }
        // Query rows: tiny (a query is a handful of tokens).
        let mut q = vec![[0f32; TABLE_DIM]; q_ids.len()];
        for (i, &id) in q_ids.iter().enumerate() {
            // SAFETY: see row_into.
            unsafe { self.row_into(id, &mut q[i]) };
        }
        // Doc per-token similarity to every query token: nq x nd floats.
        let nd = d_ids.len();
        let mut sim = vec![0f32; q_ids.len() * nd];
        let mut row = [0f32; TABLE_DIM];
        for (j, &id) in d_ids.iter().enumerate() {
            // SAFETY: see row_into.
            unsafe { self.row_into(id, &mut row) };
            for (i, qi) in q.iter().enumerate() {
                let mut acc = 0f32;
                for k in 0..TABLE_DIM {
                    acc += qi[k] * row[k];
                }
                sim[i * nd + j] = acc;
            }
        }
        // Slide the window; per query token take the max inside it, then mean
        // the per-token maxima (classic MaxSim restricted to a span).
        let w = WINDOW_TOKENS.min(nd);
        let mut best = f32::NEG_INFINITY;
        let mut best_start = 0usize;
        let mut start = 0usize;
        loop {
            let end = (start + w).min(nd);
            let mut sum = 0f32;
            for i in 0..q.len() {
                let base = i * nd;
                let mut m = f32::NEG_INFINITY;
                for j in start..end {
                    let v = sim[base + j];
                    if v > m {
                        m = v;
                    }
                }
                sum += m;
            }
            let score = sum / q.len() as f32;
            if score > best {
                best = score;
                best_start = start;
            }
            if end >= nd {
                break;
            }
            start += WINDOW_STRIDE;
        }
        (best, best_start)
    }
}

// ---------------------------------------------------------------------------
// Minimal protobuf walk. Only what this module reads; anything else is skipped
// by wire type. Precedent: src/infer/safetensors.rs, src/proto.rs.
// ---------------------------------------------------------------------------

fn varint(buf: &[u8], i: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *buf.get(*i)?;
        *i += 1;
        val |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Some(val);
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
}

/// One field's payload: a varint value, or the bytes of a length-delimited one.
#[derive(Clone, Copy)]
enum Payload<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

/// Iterate one message's fields as (field_number, wire_type, payload).
///
/// The payload is an enum rather than a bare slice because `TensorProto.dims`
/// is a repeated VARINT and the table's shape check depends on reading it;
/// returning an empty slice for varints (and pretending the number was not
/// there) would have made the dimension assertion compare the wrong thing.
struct Fields<'a> {
    buf: &'a [u8],
    i: usize,
}

impl<'a> Fields<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, i: 0 }
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = (u64, u64, Payload<'a>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.i >= self.buf.len() {
            return None;
        }
        let key = varint(self.buf, &mut self.i)?;
        let fn_ = key >> 3;
        let wt = key & 7;
        match wt {
            0 => {
                let v = varint(self.buf, &mut self.i)?;
                Some((fn_, wt, Payload::Varint(v)))
            }
            2 => {
                let len = varint(self.buf, &mut self.i)? as usize;
                let end = self.i.checked_add(len)?;
                if end > self.buf.len() {
                    return None;
                }
                let payload = &self.buf[self.i..end];
                self.i = end;
                Some((fn_, wt, Payload::Bytes(payload)))
            }
            5 => {
                let end = self.i.checked_add(4)?;
                if end > self.buf.len() {
                    return None;
                }
                let p = &self.buf[self.i..end];
                self.i = end;
                Some((fn_, wt, Payload::Bytes(p)))
            }
            1 => {
                let end = self.i.checked_add(8)?;
                if end > self.buf.len() {
                    return None;
                }
                let p = &self.buf[self.i..end];
                self.i = end;
                Some((fn_, wt, Payload::Bytes(p)))
            }
            _ => None, // groups (3/4) do not appear in ONNX exports we read
        }
    }
}

/// First LENGTH-DELIMITED payload of `field` in one message.
fn field_bytes(buf: &[u8], field: u64) -> Option<&[u8]> {
    for (fn_, wt, val) in Fields::new(buf) {
        if fn_ == field && wt == 2 {
            if let Payload::Bytes(b) = val {
                return Some(b);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// The `quick` integration: score the rerank candidates, expose a rank leg.
// ---------------------------------------------------------------------------

use super::{LocatorMode, QuickChunk, QuickOptions};

/// Fuse the judge order with the locator's static leg, RRF(k=60).
///
/// `order` arrives sorted by judge score. Candidates the locator could not
/// score fall to the worst rank rather than being dropped: a candidate the
/// judge saw must never vanish from the output because a static leg missed it.
///
/// `window_score` is keyed by CHUNK ID (`order[i]`), NOT by position. The
/// window scores are produced from the PRE-sort candidate order while this
/// function receives the POST-sort (judge) order, so a position key silently
/// reads another candidate's score as soon as the judge reorders anything —
/// which is the judge's whole job. Chunk ids are the one identity stable across
/// the sort; `fuse` below has always used them (`rank_of` keyed on `i`).
pub(crate) fn fuse_judged(
    order: Vec<usize>,
    window_score: &std::collections::HashMap<usize, f32>,
) -> Vec<usize> {
    if window_score.is_empty() {
        return order;
    }
    // Rank the located-window leg: descending score, stable on judge rank for
    // ties (the judge order is the deterministic one available here).
    let judge_rank_of: std::collections::HashMap<usize, usize> =
        order.iter().enumerate().map(|(r, &i)| (i, r)).collect();
    let mut leg: Vec<(usize, f32)> = order
        .iter()
        .map(|&chunk_id| {
            (
                chunk_id,
                window_score
                    .get(&chunk_id)
                    .copied()
                    .unwrap_or(f32::NEG_INFINITY),
            )
        })
        .collect();
    leg.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(judge_rank_of[&a.0].cmp(&judge_rank_of[&b.0]))
    });
    let worst = order.len() + 1;
    let mut leg_rank: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for (r, (chunk_id, _)) in leg.iter().enumerate() {
        leg_rank.insert(*chunk_id, r + 1);
    }
    // A candidate with no located window keeps the worst leg rank rather than
    // being dropped: the judge saw it, so it must stay in the output.
    let mut fused: Vec<(usize, f32)> = order
        .iter()
        .enumerate()
        .map(|(judge_rank, &chunk_id)| {
            let jr = (judge_rank + 1) as f32;
            let lr = leg_rank.get(&chunk_id).copied().unwrap_or(worst) as f32;
            (chunk_id, 1.0 / (60.0 + jr) + 1.0 / (60.0 + lr))
        })
        .collect();
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    fused.into_iter().map(|(i, _)| i).collect()
}

#[allow(dead_code)]
pub(crate) fn fuse(mode: LocatorMode, order: Vec<usize>, located: &LocatorRun) -> Vec<usize> {
    if mode != LocatorMode::MaxSimRrf {
        return order;
    }
    let worst = order.len() + 1;
    let mut fused: Vec<(usize, f32)> = order
        .iter()
        .enumerate()
        .map(|(r, &i)| {
            let jr = (r + 1) as f32;
            let lr = located.rank_of.get(&i).copied().unwrap_or(worst) as f32;
            (i, 1.0 / (60.0 + jr) + 1.0 / (60.0 + lr))
        })
        .collect();
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    fused.into_iter().map(|(i, _)| i).collect()
}

/// Per-candidate locator output, indexed by SLOT in the rerank order.
///
/// Slot-indexed rather than chunk-indexed on purpose: the rerank order is the
/// thing being reordered, and a slot index cannot drift if `order` is resorted.
#[derive(Default)]
pub(crate) struct LocatorRun {
    /// `pick_text[slot]` — the located window for a windowed candidate, `None`
    /// for a short one (whose whole body IS its single window).
    pub pick_text: Vec<Option<String>>,
    /// global chunk index -> 1-based rank on the static MaxSim leg.
    pub rank_of: std::collections::HashMap<usize, usize>,
    /// Candidates that got a distinct window (the ones `maxsim-rrf` would
    /// pay a second judge draw for, if it judged them).
    pub windowed: usize,
}

/// Load the table + tokenizer and score every rerank candidate.
///
/// The locator deliberately does NOT open an ORT session: it needs the
/// tokenizer and the embedding TABLE, neither of which requires a session, and
/// a session here would cost another ~40 MB and a second handle on the same
/// graph for no gain. Artifact integrity is already enforced upstream — the
/// static leg opens `PotionEmbedder` and verifies `SHA256SUMS` before this
/// runs, so a swapped table cannot reach here without having failed there
/// first (see `potion::open`).
pub(crate) fn run(
    opts: &QuickOptions<'_>,
    arena: &str,
    chunks: &[QuickChunk],
    order: &[usize],
) -> Result<LocatorRun> {
    let dir = super::potion::potion_dir();
    let onnx = dir.join("model_int8.onnx");
    let tok_path = dir.join("tok_onnx.json");
    for f in [&onnx, &tok_path] {
        if !f.is_file() {
            bail!(
                "--locator {} needs the potion artifact at {} — {} is missing. \
                 Run without --locator, or stage models/potion/",
                opts.locator.as_str(),
                dir.display(),
                f.display()
            );
        }
    }
    let table = MaxSimTable::open(&onnx)?;
    let mut tok = tokenizers::Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow::anyhow!("load locator tokenizer {}: {e}", tok_path.display()))?;
    // THE 512 TRAP. potion's tokenizer.json ships `truncation.max_length=512`;
    // leaving it on would make every long chunk read only its head, and the
    // locator would look broken for a reason that is not its arithmetic (two
    // bench lanes hit exactly this). `with_truncation(None)` is this version's
    // spelling of no_truncation.
    tok.with_truncation(None)
        .map_err(|e| anyhow::anyhow!("clear locator truncation: {e}"))?;

    let q_ids = MaxSimTable::encode_kept(&tok, opts.query)?;
    if q_ids.is_empty() {
        bail!(
            "the query has no known tokens for the locator's vocabulary — \
             every window would score 0 and the leg would be noise"
        );
    }
    let started = std::time::Instant::now();
    let mut out = LocatorRun {
        pick_text: vec![None; order.len()],
        ..Default::default()
    };
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(order.len());
    for (slot, &i) in order.iter().enumerate() {
        let body = super::chunk_body(arena, &chunks[i]);
        let d_ids = MaxSimTable::encode_kept(&tok, body)?;
        // A chunk shorter than one window IS one window: that is what keeps
        // the leg equal-N, one score per candidate however long the chunk.
        let windowed = d_ids.len() > WINDOW_TOKENS;
        if windowed {
            out.windowed += 1;
            out.pick_text[slot] = Some(best_window_text(&tok, body, &q_ids, &table)?);
        }
        scored.push((i, table.best_window(&q_ids, &d_ids)));
    }
    // Rank the leg descending; stable on the incoming order for ties so the
    // result does not depend on HashMap iteration.
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    for (rank, (i, _)) in scored.iter().enumerate() {
        out.rank_of.insert(*i, rank + 1);
    }
    if std::env::var("EGR_LOCATOR_DEBUG").is_ok() {
        for (i, sc) in &scored {
            eprintln!("LEG {:.6} {}", sc, chunks[*i].path);
        }
    }
    crate::embedder::status_line(&format!(
        "locator: {} over {} candidates ({} windowed, {} query tokens, table {:.1} MB) \
         in {} ms",
        opts.locator.as_str(),
        order.len(),
        out.windowed,
        q_ids.len(),
        table.resident_bytes() as f64 / (1024.0 * 1024.0),
        started.elapsed().as_millis()
    ));
    Ok(out)
}

/// The text of the best-scoring window, word-aligned.
///
/// Aligned to WHITESPACE-WORD boundaries rather than raw character offsets:
/// the judge is a text model, and handing it half a token's characters would
/// score differently from every bench measurement, which all sliced on words
/// (`slice_words`).
fn best_window_text(
    tok: &tokenizers::Tokenizer,
    body: &str,
    q_ids: &[u32],
    table: &MaxSimTable,
) -> Result<String> {
    let enc = tok
        .encode(body, false)
        .map_err(|e| anyhow::anyhow!("tokenize window candidates: {e}"))?;
    let offsets = enc.get_offsets();
    let ids = enc.get_ids();
    // Keep only non-UNK tokens, tracking their char offsets; the ids and
    // offsets must stay aligned with what `best_window` scored.
    let mut kept: Vec<(u32, (usize, usize))> = Vec::with_capacity(ids.len());
    for (k, &id) in ids.iter().enumerate() {
        if id != UNK_ID {
            kept.push((id, offsets[k]));
        }
    }
    if kept.len() <= WINDOW_TOKENS {
        return Ok(body.to_string());
    }
    let d_ids: Vec<u32> = kept.iter().map(|(id, _)| *id).collect();
    let (_, best_start) = table.best_window_at(q_ids, &d_ids);
    let lo_char = word_start_at_or_before(body, kept[best_start].1.0);
    let end_tok = (best_start + WINDOW_TOKENS).min(kept.len());
    let hi_char = word_end_at_or_before(body, kept[end_tok - 1].1.1);
    Ok(body[lo_char..hi_char.max(lo_char)].to_string())
}

fn word_start_at_or_before(body: &str, pos: usize) -> usize {
    let mut i = pos.min(body.len());
    while i > 0 && !body.as_bytes()[i - 1].is_ascii_whitespace() {
        i -= 1;
    }
    i
}

fn word_end_at_or_before(body: &str, pos: usize) -> usize {
    let mut i = pos.min(body.len());
    while i < body.len() && !body.as_bytes()[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

#[cfg(test)]
mod locator_tests;
