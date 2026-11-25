//! The hs1 judge on burn: `ModernBertForSequenceClassification` as a pair
//! scorer, so the cross-encoder can run on the GPU instead of ORT.
//!
//! # Why this module exists (the prize is SYSTEM RAM)
//!
//! hs1 on ORT costs the daemon ~500-600 MB of system RAM and never gives it
//! back (`VmHWM == VmRSS`, because ORT does not return its arena). On burn +
//! Vulkan the weights and the arena live in VRAM (measured on gemma: burn-Vulkan
//! holds 415 MB RSS against burn-flex's 1,222 MB), so the judge stops competing
//! with the desktop. That — not throughput — is the reason to move it.
//!
//! # Architecture, read from the artifact's own header + the ONNX graph
//!
//! Not from a model card. `models/hs-rerank-1/PROVENANCE.md` records the
//! safetensors header verbatim and `bench/hs-rerank-1/reference_forward.py`
//! is the executable statement of this reading, gated against ORT.
//!
//!   * 8 layers, hidden 384, **6 heads x head_dim 64**, FFN 1152.
//!   * `attn.Wqkv.weight` `[1152, 384]` — **fused q/k/v**, split after the
//!     projection into three 384-wide blocks, in that order.
//!   * `mlp.Wi.weight` `[2304, 384]` — **fused gate+up**, split into two
//!     1152-wide halves: gate FIRST, up SECOND (torch's `chunk(2, -1)`).
//!   * **Layer 0 has no `attn_norm`.** `embeddings.norm` plays that role, which
//!     is why the layer table has 7 `attn_norm` tensors for 8 layers. Getting
//!     this wrong normalises the first block twice and still produces finite,
//!     plausible logits.
//!   * **`sans_pos`** (`position_embedding_type`): no learned position table —
//!     confirmed, the header has no such tensor. Do not invent one.
//!   * **No body biases.** ModernBERT is bias-free; `classifier.bias` is the
//!     only one in the file.
//!   * Attention is **bidirectional** and full on layers 0, 3, 6 and
//!     ±[`SLIDING_WINDOW`] elsewhere (`global_attn_every_n_layers: 3`).
//!     `config.json`'s `local_attention: 128` is the WIDTH; the graph compares
//!     `|q - k| <= 64`. Measured on the banked pairs: window 64 gives max
//!     |logit delta| 2.5e-2 against ORT, window 128 gives 2.0e-1, so 64 is
//!     the number and 128 is a 8x worse reading of the same config line.
//!   * RoPE theta **160000** (not the 1e4 llama default, not gemma's 1e6),
//!     non-NeoX (`rotate_half = cat(-x2, x1)`), `attention_scaling = 1.0`.
//!   * Pooling is **CLS** (position 0 — always real, so no length arithmetic),
//!     then `head.dense` -> tanh-GELU -> `head.norm` -> `classifier` -> `+bias`.
//!
//! # Numerics
//!
//! f32 throughout. The artifact is F16 and F16->f32 is exact, so this is the
//! fp32 path (`safetensors::half_to_f32`). The gate against ORT is on LOGITS,
//! not vectors: `numerics::GATE_MIN_COSINE` compares embeddings and does not
//! apply here. See `tests::burn_logits_match_ort`.

use anyhow::{Context, Result};
use burn::tensor::activation::{gelu_approximate, softmax};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use tokenizers::Encoding;

use crate::infer::safetensors::SafetensorsFile;
use crate::infer::{LoadRequest, LoadedScorer, RuntimeKind, ScoredOutput};

// --- architecture constants, from the header + config.json -------------------
const HIDDEN: usize = 384;
const NUM_LAYERS: usize = 8;
const NUM_HEADS: usize = 6;
const HEAD_DIM: usize = 64;
const INTERMEDIATE: usize = 1152;
const VOCAB: usize = 256_000;
/// `layer_norm_eps` / `norm_eps`: 1e-5, and every norm in this graph is a
/// LayerNorm (weight, no bias) — NOT an RMSNorm. Using gemma's `(1 + w)` or
/// Qwen3's eps-inside-mean here shifts every logit.
const EPS: f32 = 1e-5;
/// `local_rope_theta` and `global_rope_theta` are both 160000.
const ROPE_THETA: f64 = 160_000.0;
/// Symmetric half-width of the sliding window. `local_attention: 128` is the
/// WIDTH (half on each side of the diagonal), and the export compares against
/// 128/2. Measured, not assumed — see the module doc.
const SLIDING_WINDOW: usize = 64;
/// `global_attn_every_n_layers`: layer `i` is full attention when `i % 3 == 0`.
const GLOBAL_EVERY: usize = 3;
/// `max_position_embeddings`, and the RoPE table ceiling. A longer sequence is
/// an error naming this constant, never a silently truncated forward.
const MAX_SEQ: usize = 8192;

/// One decoder block. Weights are plain `Tensor<2>`/`Tensor<1>` (no `Param`):
/// a scorer never trains, so an autodiff wrapper would only cost indirection.
/// The value masked scores are replaced with. NOT `-inf`.
///
/// `-inf` is the obvious choice and it is wrong for a BATCHED forward: a query
/// row whose keys are ALL masked — a padding position in the trailing rows of a
/// padded batch — softmaxes to `NaN` (every logit is `-inf`, so `-inf - max` is
/// `NaN`). The `v` row it then produces is `NaN`, and a real row that attends
/// to it with weight 0 gets `0.0 * NaN == NaN`, which poisons the whole CLS
/// token through the residual stream.
///
/// Measured 2026-11-23 on the banked pairs: with `-inf`, 7 of 24 queries
/// returned NaN logits from an otherwise correct forward (the 17 finite ones
/// matched ORT to 1.5e-2, which is the F16-storage residual). A large finite
/// floor keeps every row finite, and a masked key still contributes exactly 0
/// to a real row because `exp(MASK_NEG - max)` underflows to 0 in f32.
const MASK_NEG: f32 = -1.0e30;

struct Layer {
    /// `None` on layer 0 — `embeddings.norm` already normalised it.
    attn_norm: Option<Tensor<1>>,
    /// `[384, 1152]` (transposed once at load from the checkpoint's `[1152,384]`).
    wqkv: Tensor<2>,
    /// `[384, 384]`.
    wo: Tensor<2>,
    mlp_norm: Tensor<1>,
    /// `[384, 2304]`.
    wi: Tensor<2>,
    /// `[1152, 384]`.
    mlp_wo: Tensor<2>,
}

struct ModernBertScorer {
    embed_tokens: Tensor<2>,
    embeddings_norm: Tensor<1>,
    layers: Vec<Layer>,
    final_norm: Tensor<1>,
    /// `[384, 384]`.
    head_dense: Tensor<2>,
    head_norm: Tensor<1>,
    /// `[384, 1]` — the checkpoint stores `[1, 384]` and we transpose once.
    classifier: Tensor<2>,
    classifier_bias: Tensor<1>,
    /// RoPE tables `[max_seq, head_dim]`, grown to the longest sequence
    /// forwarded. `sans_pos` means these are the ONLY positional signal.
    cos: Tensor<2>,
    sin: Tensor<2>,
    rope_len: usize,
    device: Device,
}

impl ModernBertScorer {
    fn load(path: &str, device: &Device) -> Result<Self> {
        let mut st = SafetensorsFile::open(std::path::Path::new(path))
            .with_context(|| format!("open hs1 safetensors {path}"))?;

        let embed_tokens: Tensor<2> =
            read_tensor(&mut st, "model.embeddings.tok_embeddings.weight", device)?;
        expect2("tok_embeddings", &embed_tokens, [VOCAB, HIDDEN])?;
        let embeddings_norm = read_vec(&mut st, "model.embeddings.norm.weight", device)?;
        expect1("embeddings.norm", &embeddings_norm, HIDDEN)?;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        let mut absent_attn_norm = 0usize;
        for i in 0..NUM_LAYERS {
            let l = format!("model.layers.{i}");
            // `safetensors::shape` returns None for a missing tensor, which is
            // exactly the signal for layer 0's absent `attn_norm`.
            let attn_norm = if st.shape(&format!("{l}.attn_norm.weight")).is_some() {
                let w = read_vec(&mut st, &format!("{l}.attn_norm.weight"), device)?;
                expect1("attn_norm", &w, HIDDEN)?;
                Some(w)
            } else {
                absent_attn_norm += 1;
                None
            };
            anyhow::ensure!(
                (i == 0) == attn_norm.is_none(),
                "layer {i} {} an `attn_norm`, but the artifact has one on every layer except 0 \
                 (`embeddings.norm` plays that role there). This checkpoint is not the \
                 architecture this port implements.",
                if attn_norm.is_none() { "lacks" } else { "has" }
            );

            // [out, in] in the checkpoint -> [in, out] once, here, visibly.
            let wqkv =
                read_tensor(&mut st, &format!("{l}.attn.Wqkv.weight"), device)?.swap_dims(0, 1);
            expect2("attn.Wqkv", &wqkv, [HIDDEN, 3 * HIDDEN])?;
            let wo = read_tensor(&mut st, &format!("{l}.attn.Wo.weight"), device)?.swap_dims(0, 1);
            expect2("attn.Wo", &wo, [HIDDEN, HIDDEN])?;
            let mlp_norm = read_vec(&mut st, &format!("{l}.mlp_norm.weight"), device)?;
            expect1("mlp_norm", &mlp_norm, HIDDEN)?;
            let wi = read_tensor(&mut st, &format!("{l}.mlp.Wi.weight"), device)?.swap_dims(0, 1);
            expect2("mlp.Wi", &wi, [HIDDEN, 2 * INTERMEDIATE])?;
            let mlp_wo =
                read_tensor(&mut st, &format!("{l}.mlp.Wo.weight"), device)?.swap_dims(0, 1);
            expect2("mlp.Wo", &mlp_wo, [INTERMEDIATE, HIDDEN])?;

            layers.push(Layer {
                attn_norm,
                wqkv,
                wo,
                mlp_norm,
                wi,
                mlp_wo,
            });
        }
        anyhow::ensure!(
            absent_attn_norm == 1,
            "expected exactly one layer without `attn_norm` (layer 0), found {absent_attn_norm}"
        );

        let final_norm = read_vec(&mut st, "model.final_norm.weight", device)?;
        expect1("final_norm", &final_norm, HIDDEN)?;
        let head_dense = read_tensor(&mut st, "head.dense.weight", device)?.swap_dims(0, 1);
        expect2("head.dense", &head_dense, [HIDDEN, HIDDEN])?;
        let head_norm = read_vec(&mut st, "head.norm.weight", device)?;
        expect1("head.norm", &head_norm, HIDDEN)?;
        let classifier = read_tensor(&mut st, "classifier.weight", device)?.swap_dims(0, 1);
        expect2("classifier", &classifier, [HIDDEN, 1])?;
        let classifier_bias = read_vec(&mut st, "classifier.bias", device)?;
        expect1("classifier.bias", &classifier_bias, 1)?;

        // No positional table: assert the ABSENCE, because adding one would be
        // a plausible-looking change that silently shifts every logit.
        for forbidden in [
            "model.embeddings.position_embeddings.weight",
            "model.position_embeddings.weight",
        ] {
            anyhow::ensure!(
                st.shape(forbidden).is_none(),
                "`{forbidden}` exists: this checkpoint has a learned position table and \
                 `position_embedding_type: sans_pos` does not apply. Stop — the port's RoPE-only \
                 positional handling would be wrong for it."
            );
        }

        let (cos, sin) = rope_tables(MAX_SEQ, device);
        eprintln!(
            "[burn] hs1 scorer loaded from {path}: {NUM_LAYERS} layers, hidden {HIDDEN}, \
             {NUM_HEADS}x{HEAD_DIM}, window {SLIDING_WINDOW} (layers {} global), RoPE theta \
             {ROPE_THETA:.0}, CLS pooling",
            (0..NUM_LAYERS)
                .filter(|i| i % GLOBAL_EVERY == 0)
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );

        Ok(Self {
            embed_tokens,
            embeddings_norm,
            layers,
            final_norm,
            head_dense,
            head_norm,
            classifier,
            classifier_bias,
            cos,
            sin,
            rope_len: MAX_SEQ,
            device: device.clone(),
        })
    }

    /// Tables long enough for `seq`, rebuilt only when a longer sequence
    /// arrives. At 8192 x 64 x 4 B x 2 that is 4.2 MB, so the ceiling is cheap;
    /// a per-forward rebuild would be ~70 KB of transcendentals per call.
    fn rope_for(&mut self, seq: usize) -> (Tensor<2>, Tensor<2>) {
        if seq > self.rope_len {
            let (cos, sin) = rope_tables(seq, &self.device);
            self.cos = cos;
            self.sin = sin;
            self.rope_len = seq;
        }
        (self.cos.clone(), self.sin.clone())
    }

    /// One forward over `[batch, seq]` ids (0 = pad). Returns `[batch]` logits.
    fn forward(&mut self, ids: Tensor<2, Int>, real: Tensor<2, Bool>) -> Result<Tensor<1>> {
        let [batch, seq] = ids.dims();
        anyhow::ensure!(
            seq <= MAX_SEQ,
            "sequence length {seq} exceeds the hs1 port's {MAX_SEQ}-position RoPE ceiling \
             (max_position_embeddings). Raise MAX_SEQ in src/infer/modernbert_scorer.rs only \
             with a measurement — the model's own limit is what bakes the cost."
        );

        // Token embedding, then `embeddings.norm` — which for layer 0 IS the
        // attention norm. No sqrt(hidden) scaling: that is gemma-2's
        // `ScaledWordEmbedding`, and copying it here would shift every logit.
        let mut hidden: Tensor<3> = self
            .embed_tokens
            .clone()
            .select(0, ids.reshape([batch * seq]))
            .reshape([batch, seq, HIDDEN]);
        hidden = layer_norm(hidden, self.embeddings_norm.clone(), HIDDEN);

        // `real` is true = PADDING (burn's attention contract). Expand to
        // [b,1,1,s] once; the two attention geometries add their own band.
        let pad = real
            .reshape([batch, 1, 1, seq])
            .expand([batch, 1, seq, seq]);
        let full = pad.clone();
        let windowed = pad | window_mask(seq, &self.device);

        let (cos, sin) = self.rope_for(seq);
        let (q_cos, q_sin) = (cos.slice([0..seq]), sin.slice([0..seq]));

        for (idx, layer) in self.layers.iter().enumerate() {
            let residual = hidden.clone();
            let attn_in = match &layer.attn_norm {
                Some(w) => layer_norm(hidden.clone(), w.clone(), HIDDEN),
                None => hidden.clone(),
            };

            // Fused q/k/v: ONE projection, then split into three 384 blocks.
            let qkv = matmul(attn_in, layer.wqkv.clone());
            let q = qkv.clone().narrow(2, 0, HIDDEN);
            let k = qkv.clone().narrow(2, HIDDEN, HIDDEN);
            let v = qkv.narrow(2, 2 * HIDDEN, HIDDEN);

            let q = q.reshape([batch, seq, NUM_HEADS, HEAD_DIM]).swap_dims(1, 2);
            let k = k.reshape([batch, seq, NUM_HEADS, HEAD_DIM]).swap_dims(1, 2);
            let v = v.reshape([batch, seq, NUM_HEADS, HEAD_DIM]).swap_dims(1, 2);

            let q = apply_rope(q, q_cos.clone(), q_sin.clone(), seq);
            let k = apply_rope(k, q_cos.clone(), q_sin.clone(), seq);

            let scores = q.matmul(k.swap_dims(2, 3)) * (HEAD_DIM as f32).powf(-0.5);
            // Global layers keep only the pad mask; local layers add the band.
            let mask = if idx % GLOBAL_EVERY == 0 {
                full.clone()
            } else {
                windowed.clone()
            };
            let scores = scores.mask_fill(mask, MASK_NEG);
            let probs = softmax(scores, 3);
            let ctx = probs.matmul(v);

            let ctx: Tensor<3> = ctx
                .swap_dims(1, 2)
                .reshape([batch, seq, NUM_HEADS * HEAD_DIM]);
            hidden = residual + matmul(ctx, layer.wo.clone());

            let residual = hidden.clone();
            let h = layer_norm(hidden, layer.mlp_norm.clone(), HIDDEN);
            let gate_up = matmul(h, layer.wi.clone());
            // gate FIRST, up SECOND — torch's `chunk(2, -1)`, verified against
            // the ONNX's Split node order, not guessed from the name.
            let gate = gate_up.clone().narrow(2, 0, INTERMEDIATE);
            let up = gate_up.narrow(2, INTERMEDIATE, INTERMEDIATE);
            let ff = matmul(gelu_approximate(gate) * up, layer.mlp_wo.clone());
            hidden = residual + ff;
        }

        let hidden = layer_norm(hidden, self.final_norm.clone(), HIDDEN);
        // CLS pooling: token 0, which is always real (never a pad position, so
        // there is no `len-1` arithmetic to get wrong — the f2llm bug class).
        let cls: Tensor<2> = hidden.narrow(1, 0, 1).reshape([batch, HIDDEN]);

        let d = matmul2(cls, self.head_dense.clone());
        let d = layer_norm2(gelu_approximate(d), self.head_norm.clone());
        let logits =
            matmul2(d, self.classifier.clone()).add(self.classifier_bias.clone().reshape([1, 1]));
        Ok(logits.reshape([batch]))
    }
}

impl LoadedScorer for ModernBertScorer {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::Burn
    }

    fn score(&mut self, encodings: &[Encoding]) -> Result<ScoredOutput> {
        let batch = encodings.len();
        anyhow::ensure!(
            batch > 0,
            "burn scorer received an empty batch — a judge must never score zero pairs"
        );
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(1)
            .max(1);

        // `true` = PADDING, burn's contract. A pair's ids and mask are the
        // tokenizer's own (`encode(q, doc)` already inserted the separators).
        let mut ids = vec![0i64; batch * max_len];
        let mut padded = vec![true; batch * max_len];
        for (row, enc) in encodings.iter().enumerate() {
            let row_ids = enc.get_ids();
            let row_mask = enc.get_attention_mask();
            anyhow::ensure!(
                row_ids.len() == row_mask.len(),
                "tokenizer produced mismatched ids/mask lengths for a pair"
            );
            anyhow::ensure!(
                !row_ids.is_empty(),
                "empty pair encoding — a judge must never score empty text"
            );
            let base = row * max_len;
            for (col, id) in row_ids.iter().enumerate() {
                anyhow::ensure!(
                    (*id as usize) < VOCAB,
                    "pair {row} col {col}: token id {id} is outside the {VOCAB}-entry vocabulary"
                );
                ids[base + col] = *id as i64;
                // The tokenizer's mask is 1 for real; keep it, so a special
                // token the template marks 0 is not silently treated as text.
                padded[base + col] = row_mask[col] == 0;
            }
        }

        let ids_t: Tensor<2, Int> =
            Tensor::from_data(TensorData::new(ids, [batch, max_len]), &self.device);
        let pad_t: Tensor<2, Bool> =
            Tensor::from_data(TensorData::new(padded, [batch, max_len]), &self.device);

        let logits = self.forward(ids_t, pad_t)?;
        let scores = logits
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("decode burn hs1 logits: {e}"))?;
        anyhow::ensure!(
            scores.len() == batch,
            "burn hs1 returned {} logits for {batch} pair(s)",
            scores.len()
        );
        // The forward stages device-bound temporaries on the host (the 393 MB
        // embedding table's gather, the softmax workspace). glibc does not give
        // those pages back on its own, and the daemon never trims between
        // requests, so WITHOUT this the judge's resident set is the arena's
        // peak forever — measured 2026-11-23: 489 MB RSS untrimmed against
        // 157 MB after a trim, i.e. the GPU judge would have cost MORE system
        // RAM than the ORT path it exists to replace. Cheap (a few ms, and this
        // is already a 10 ms-plus forward) and it is the whole point.
        trim_allocator();
        Ok(ScoredOutput { scores })
    }
}

/// Build the scorer for `load_scorer`. Split from [`BurnRuntime::load_scorer`]
/// so the pooling/feature refusals are testable without a 227 MB artifact.
pub(crate) fn open(req: &LoadRequest<'_>) -> Result<Box<dyn LoadedScorer>> {
    anyhow::ensure!(
        req.pooling == crate::infer::Pooling::GraphScalar,
        "`{}` declares {:?} pooling; the burn pair scorer serves graph-scalar models \
         (cross-encoders) only",
        req.model_name,
        req.pooling
    );
    let device_kind = crate::infer::burn_device::BurnDevice::from_env()?;
    // Device BEFORE announce: the line names the backend that came UP, so a
    // refused `EGR_BURN_DEVICE=vulkan` must not print "vulkan (fused GPU)"
    // first (measured 2026-11-24 — it was the only line a human saw above the
    // error). The refusal is `NoAdapter`, which the daemon turns into a
    // permanent refusal naming the missing adapter.
    let device = device_kind.device()?;
    device_kind.announce();
    let path = req
        .weights
        .to_str()
        .with_context(|| format!("weight path is not valid UTF-8: {}", req.weights.display()))?;
    let m = ModernBertScorer::load(path, &device)?;
    // The load stages each tensor as a host `Vec<f32>` before copying it to the
    // device — the embedding table alone is 256000 x 384 x 4 B = 393 MB. glibc
    // keeps that arena after the Vec drops, so a daemon that loaded the judge
    // once would hold ~300 MB of freed-but-resident pages forever, which is
    // exactly the ORT defect this port exists to remove. Measured on the daemon
    // 2026-11-23: 492 MB RSS with the arena, 155 MB after a trim.
    trim_allocator();
    eprintln!(
        "[burn] hs1 scorer on {} — {:.0} MB of f32 weights resident on that device",
        device_kind.as_str(),
        (VOCAB * HIDDEN
            + NUM_LAYERS
                * (3 * HIDDEN * HIDDEN
                    + HIDDEN * HIDDEN
                    + 2 * INTERMEDIATE * HIDDEN
                    + INTERMEDIATE * HIDDEN)
            + 2 * HIDDEN * HIDDEN
            + HIDDEN) as f64
            * 4.0
            / 1e6
    );
    Ok(Box::new(m))
}

/// Return freed heap pages to the OS, so a glibc arena cannot masquerade as
/// live memory.
///
/// The load path stages a whole tensor as a host `Vec<f32>` before copying it
/// to the device, and the 393 MB embedding table leaves an arena glibc keeps.
/// Without this the judge holds ~300 MB of freed pages forever — the exact ORT
/// defect the GPU port exists to remove. A no-op where `malloc_trim` is absent
/// (non-glibc).
pub(crate) fn trim_allocator() {
    #[cfg(target_os = "linux")]
    unsafe {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        malloc_trim(0);
    }
}

// ---------------------------------------------------------------------------
// Tensor helpers
// ---------------------------------------------------------------------------

/// `[..., hidden] @ [hidden, out] -> [..., out]` at rank 3. burn's `matmul`
/// has no implicit broadcast, so the activation flattens to `[batch*seq, h]`.
fn matmul(x: Tensor<3>, w: Tensor<2>) -> Tensor<3> {
    let [b, s, h] = x.dims();
    let out = w.dims()[1];
    x.reshape([b * s, h]).matmul(w).reshape([b, s, out])
}

/// Rank-2 twin, for the classification head after CLS pooling.
fn matmul2(x: Tensor<2>, w: Tensor<2>) -> Tensor<2> {
    x.matmul(w)
}

/// LayerNorm over the last axis, weight multiplied, no bias — ModernBERT's
/// `nn.LayerNorm(hidden, eps=1e-5, bias=False)`. Population variance, which is
/// what ONNX `LayerNormalization` computes, so the two sides agree by
/// construction rather than by tolerance.
fn layer_norm(x: Tensor<3>, weight: Tensor<1>, dim: usize) -> Tensor<3> {
    let mean = x.clone().mean_dim(2);
    let centered = x - mean;
    let var = centered.clone().powi_scalar(2).mean_dim(2);
    (centered / (var + EPS).powf_scalar(0.5)) * weight.reshape([1, 1, dim])
}

fn layer_norm2(x: Tensor<2>, weight: Tensor<1>) -> Tensor<2> {
    let d = x.dims()[1];
    let mean = x.clone().mean_dim(1);
    let centered = x - mean;
    let var = centered.clone().powi_scalar(2).mean_dim(1);
    (centered / (var + EPS).powf_scalar(0.5)) * weight.reshape([1, d])
}

/// `[max_seq, head_dim]` cos/sin. `inv_freq[i] = 1 / theta^(2i/dim)` and
/// `emb = cat(freqs, freqs)` at FULL head width, so [`apply_rope`] rotates the
/// first half against the second — the non-NeoX scheme this model uses
/// (`rope_type: "default"`).
fn rope_tables(max_seq: usize, device: &Device) -> (Tensor<2>, Tensor<2>) {
    let half = HEAD_DIM / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| (1.0 / ROPE_THETA.powf((2.0 * i as f64) / HEAD_DIM as f64)) as f32)
        .collect();
    let inv_freq: Tensor<1> = Tensor::from_data(TensorData::new(inv, [half]), device);
    let pos: Vec<f32> = (0..max_seq).map(|p| p as f32).collect();
    let pos: Tensor<1> = Tensor::from_data(TensorData::new(pos, [max_seq]), device);
    let freqs = pos.reshape([max_seq, 1]) * inv_freq.reshape([1, half]);
    let emb = Tensor::cat(vec![freqs.clone(), freqs], 1);
    (emb.clone().cos(), emb.sin())
}

/// `x * cos + rotate_half(x) * sin`, cos/sin `[seq, head_dim]`.
fn apply_rope(x: Tensor<4>, cos: Tensor<2>, sin: Tensor<2>, seq: usize) -> Tensor<4> {
    let half = HEAD_DIM / 2;
    let cos = cos.slice([0..seq]).reshape([1, 1, seq, HEAD_DIM]);
    let sin = sin.slice([0..seq]).reshape([1, 1, seq, HEAD_DIM]);
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.clone().narrow(3, half, half);
    // rotate_half(x) = cat(-x2, x1)
    let rotated = Tensor::cat(vec![x2.neg(), x1], 3);
    x * cos + rotated * sin
}

/// Symmetric band, `true` = masked out: positions more than
/// [`SLIDING_WINDOW`] apart cannot attend. Built from arange arithmetic rather
/// than a host `Vec<bool>` — a 8192-token sequence would be 67M bools there.
fn window_mask(seq: usize, device: &Device) -> Tensor<4, Bool> {
    let idx: Tensor<1, Int> = Tensor::arange(0..seq as i64, device);
    let rows = idx.clone().reshape([seq, 1]);
    let cols = idx.reshape([1, seq]);
    let diff = (rows - cols).abs();
    diff.greater_elem(SLIDING_WINDOW as i64)
        .reshape([1, 1, seq, seq])
}

fn read_tensor<const D: usize>(
    st: &mut SafetensorsFile,
    name: &str,
    device: &Device,
) -> Result<Tensor<D>> {
    let shape = st
        .shape(name)
        .ok_or_else(|| anyhow::anyhow!("{name}: not present in the checkpoint"))?
        .to_vec();
    anyhow::ensure!(
        shape.len() == D,
        "{name}: expected a {D}-D tensor, checkpoint has {shape:?}"
    );
    // Streamed: the F16 embedding table is 196 MB raw and 393 MB as f32; a
    // whole raw twin beside it was 955 -> 767 MB VmHWM (docs/REPORT-RSS.md).
    let (data, _) = st.read_f32_streamed(name)?;
    Ok(Tensor::from_data(TensorData::new(data, shape), device))
}

fn read_vec(st: &mut SafetensorsFile, name: &str, device: &Device) -> Result<Tensor<1>> {
    read_tensor(st, name, device)
}

/// Shape asserts, so a wrong checkpoint fails with the tensor that decided it
/// rather than a logit gate nobody can attribute.
fn expect2(name: &str, t: &Tensor<2>, want: [usize; 2]) -> Result<()> {
    let got = t.dims();
    anyhow::ensure!(
        got == want,
        "{name}: shape {got:?}, expected {want:?} — the checkpoint is not the architecture this \
         port implements (8 layers / hidden 384 / 6 heads x 64 / FFN 1152)"
    );
    Ok(())
}

fn expect1(name: &str, t: &Tensor<1>, want: usize) -> Result<()> {
    let got = t.dims();
    anyhow::ensure!(
        got == [want],
        "{name}: shape {got:?}, expected [{want}] — the checkpoint is not the architecture this \
         port implements"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
