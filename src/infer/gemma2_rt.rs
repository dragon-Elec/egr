//! EmbeddingGemma-2 text tower on burn — `Pooling::Mean` models, 24-layer gemma2.
//!
//! Transcribed op-for-op from the verified probe
//! (`/media/ray/data/scratch/gemma-burn/src/model.rs`, 2026-11-16/17: cosine
//! 1.000000 vs the prior multimodal-checkpoint run and 0.999906 min vs ORT
//! int8), which was itself ported from
//! `transformers/models/embedding_gemma2/modeling_embedding_gemma2.py` and
//! `tf-gemma4.py`. The why-comments below record the probe's findings; do not
//! "clean them up" without re-running the gate.
//!
//! ## Why hand-written rather than burn-onnx
//! The ONNX graph cannot be imported: it contains `RotaryEmbedding` (unsupported
//! op) and `MatMulNBits` (unlisted), so the exported blob is a dead end for a
//! burn-native path.
//!
//! ## Architecture as verified against that source (NOT as the model card said)
//! * 24 layers, hidden 512, FFN 2048, 4 query heads.
//! * `head_dim` is **256** on sliding layers, **512** on full layers
//!   (per-layer config: layers 5/11/17/23 are `full_attention`, i.e.
//!   `(idx + 1) % 6 == 0`). KV heads 2 and 1 respectively.
//! * `sliding_window: 512` is a **radius**: `abs(q_idx - kv_idx) <= 512`, i.e.
//!   the symmetric 1024-wide window the model card quotes.
//! * Attention is **bidirectional** — this is an encoder: `is_causal = False`,
//!   no KV cache, no KV sharing between layers.
//! * `scaling = 1.0`, *not* `1/sqrt(head_dim)`.
//! * RMSNorm is plain `x_normalized * weight`, **not** gemma-1's
//!   `x * (1 + weight)`. Checkpoint stats confirm: `input_layernorm.weight` has
//!   mean 6.57, which under `1 + w` would be a nonsensical gain.
//! * Every layer has a third residual sub-block, the PLE block
//!   (`per_layer_input_gate` -> gelu -> `* per_layer_input` ->
//!   `per_layer_projection` -> RMSNorm -> residual add). PLE is projected ONCE
//!   before the layer loop and sliced per layer — projecting per layer would be
//!   24 identical matmuls.
//! * Then `hidden_states *= layer_scalar` (layer 0 holds 0.3906, a trained
//!   scalar, not the `ones` the init code writes).
//! * `q_norm`/`k_norm` (with gain) and `v_norm` (gain-free) act per head *after*
//!   the head reshape and *before* RoPE.
//! * RoPE theta 10_000 on sliding layers, 1_000_000 on full layers, with the
//!   dimension taken from that layer's own `head_dim`.
//! * Activation is `gelu_pytorch_tanh` -> `gelu_approximate` in burn.
//! * Output: final RMSNorm -> `embedding_projection` (512->768) -> mean-pool
//!   over real tokens -> L2-normalize. The source notes per-token projection is
//!   equivalent to projecting after pooling, which is why pooling happens after.
//!
//! ## Transcription deltas from the probe (deliberate, each one load-bearing)
//! 1. **Mask interface.** The probe took `pad_mask: &[Vec<bool>]` (true = REAL)
//!    and built Bool tensors internally with the OPPOSITE polarity (true =
//!    masked out). The seam (`infer::LoadedModel::embed`) hands a runtime
//!    already-packed tensors, and its burn path builds `true = masked out`, so
//!    this port takes `Tensor<2, Bool>` directly with **true = masked out** and
//!    keeps the probe's internal constructions byte-for-byte otherwise: pad
//!    positions masked, band = `abs(q - kv) > SLIDING_WINDOW`, OR'd with pad.
//!    Mixing the polarities yields confident garbage, so
//!    `tests::pad_mask_polarity_is_true_equals_masked` pins it.
//! 2. **MAX_SEQ from `limits`, not 1024.** The probe capped RoPE tables at 1024
//!    because its own harness never went past that. egr's shipped policy lives
//!    in `limits.rs`: the tokenizer truncates at the resolved limit
//!    (`EGR_MAX_TOKENS`, default 2048, guarded against gemma's 262144
//!    `max_position_embeddings`), so the tables are sized to that resolved limit
//!    — the only sequence length the shipped path can hand us. Sizing them to
//!    the 262144 ceiling instead would allocate 1.6 GB of f32 tables (768 dims ×
//!    262144 × 4 B × 2 halves) on a 7.6 GB box, which is the OOM shape
//!    AGENTS.md forbids. A batch longer than the tables is a LOUD error naming
//!    the limit, never a silent truncation or an index-out-of-bounds.
//! 3. **GQA: expansion vs grouped, measured not inherited.** `expand_kv_heads`
//!    repeats each KV head to match the query head count (burn's `attention`
//!    requires equal counts on CubeCL, which derives the output shape from both
//!    operands). `GqaMode::Grouped` runs one `attention` call per KV head over
//!    that head's query block instead — different tiling of the same math. The
//!    A/B runs in `tests::gqa_paths_agree` and the convention itself is
//!    independently proven by the end-to-end gate against ORT/the probe
//!    reference (which uses transformers' true GQA). `EGR_GEMMA_GQA` selects the
//!    arm at load; the default is `expand`.
//! 4. **MRL lives in one place.** The shipped gemma path slices 768 -> `dim`
//!    (256 by default) and re-normalizes (`embedder::GemmaEmbedder::infer`). This
//!    port calls the SAME helper (`crate::embedder::mrl_truncate`) so the two
//!    runtimes cannot drift on the one operation that defines the output width.
//!
//! Numerics: f32 throughout. The checkpoint is bf16 and BF16->f32 is exact, so
//! this is the fp32 reference path.

use anyhow::{Context, Result};
use burn::module::Param;
use burn::nn::Linear;
use burn::tensor::activation::gelu_approximate;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};

use crate::infer::safetensors::SafetensorsFile;

pub const HIDDEN: usize = 512;
pub const NUM_LAYERS: usize = 24;
pub const NUM_HEADS: usize = 4;
pub const HEAD_DIM_LOCAL: usize = 256;
pub const HEAD_DIM_GLOBAL: usize = 512;
pub const KV_HEADS_LOCAL: usize = 2;
pub const KV_HEADS_GLOBAL: usize = 1;
pub const PLE_DIM: usize = 512;
/// Width after `embedding_projection` (before the MRL slice).
pub const EMBED_DIM: usize = 768;

/// Sentinel tap index for the state after the final RMSNorm, before the
/// 512->768 projection. Far above `NUM_LAYERS` so it can never collide.
pub const TAP_FINAL: usize = usize::MAX;
pub const RMS_EPS: f32 = 1e-6;
/// Inclusive radius from the config docstring: `abs(q - kv) <= 512`.
pub const SLIDING_WINDOW: usize = 512;

/// Which GQA implementation the forward uses. A value that is ever swept starts
/// as a knob (repo rule): `EGR_GEMMA_GQA=expand|grouped`, default `expand`.
/// A `--flag` twin can come later if this survives; env-only is enough for the
/// A/B, and a junk value is a loud error at load rather than a silent default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GqaMode {
    /// Repeat each KV head to the query head count, one `attention` call.
    Expand,
    /// One `attention` call per KV head over that head's query block.
    Grouped,
}

impl GqaMode {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "expand" => Some(GqaMode::Expand),
            "grouped" => Some(GqaMode::Grouped),
            _ => None,
        }
    }

    fn from_env() -> Result<Self> {
        match std::env::var("EGR_GEMMA_GQA") {
            Err(_) => Ok(GqaMode::Expand),
            Ok(v) => GqaMode::parse(&v).ok_or_else(|| {
                anyhow::anyhow!("EGR_GEMMA_GQA={v:?} is not a GQA mode — use `expand` or `grouped`")
            }),
        }
    }
}

/// RoPE table length, from egr's shipped token-limit policy (see delta 2).
///
/// Resolved once at load. The error from `limits::resolve` (a junk
/// `EGR_MAX_TOKENS`, or one above gemma's 262144 ceiling) propagates: a model
/// that quietly picked a length different from the one the tokenizer enforces
/// would be the exact "two sources of truth" bug `limits.rs` exists to kill.
fn max_seq() -> Result<usize> {
    let lim = crate::limits::resolve(crate::ceremony::Kind::Gemma)?
        .context("gemma must have a token-limit policy")?;
    Ok(lim.token_limit.max(16))
}

/// Repeat each KV head `group` times along the head axis, i.e. the
/// `repeat_interleave` the reference performs implicitly for GQA.
///
/// **Why this exists.** `burn::tensor::module::attention` documents query and
/// key/value as the same `num_heads`, and the CubeCL scheduler enforces it: it
/// derives the output shape from both operands, so a GQA layer (4 query heads
/// against 2 or 1 KV heads) panics with `IncompatibleDims { left: 4, right: 2 }`
/// on Vulkan. The flex kernel broadcasts instead of panicking, so this only ever
/// showed up on the GPU path — but broadcasting and expanding are the same
/// arithmetic (query head j reads kv head `j / group`), so doing the expansion
/// explicitly is correct on every backend and costs a few narrow+cat ops over
/// small `[b, s, d]` slices.
fn expand_kv_heads(x: Tensor<4>, group: usize) -> Tensor<4> {
    let [batch, heads, seq, dim] = x.dims();
    if group <= 1 {
        return x;
    }
    let mut parts = Vec::with_capacity(heads * group);
    for h in 0..heads {
        let one = x.clone().narrow(1, h, 1);
        for _ in 0..group {
            parts.push(one.clone());
        }
    }
    Tensor::cat(parts, 1).reshape([batch, heads * group, seq, dim])
}

/// `(idx + 1) % 6 == 0` — layers 5, 11, 17, 23 carry `full_attention`.
pub fn is_global_layer(idx: usize) -> bool {
    (idx + 1) % 6 == 0
}

fn head_dim_of(layer: usize) -> usize {
    if is_global_layer(layer) {
        HEAD_DIM_GLOBAL
    } else {
        HEAD_DIM_LOCAL
    }
}

fn kv_heads_of(layer: usize) -> usize {
    if is_global_layer(layer) {
        KV_HEADS_GLOBAL
    } else {
        KV_HEADS_LOCAL
    }
}

fn rope_theta_of(layer: usize) -> f64 {
    if is_global_layer(layer) {
        1_000_000.0
    } else {
        10_000.0
    }
}

/// RMSNorm over the last axis of a 4-D tensor.
///
/// Order matters and is preserved from the source: eps goes *inside* the mean,
/// and the reciprocal is `powf(-0.5)` rather than `rsqrt` — the source comments
/// that it uses `pow` to match JAX numerics.
fn rms_norm_last4(x: Tensor<4>, weight: Option<Tensor<1>>, dim: usize) -> Tensor<4> {
    let mean_sq = x.clone().powi_scalar(2).mean_dim(3) + RMS_EPS;
    let normed = x * mean_sq.powf_scalar(-0.5);
    match weight {
        Some(w) => normed * w.reshape([1, 1, 1, dim]),
        None => normed,
    }
}

/// RMSNorm over the last axis of a 3-D `[batch, seq, hidden]` tensor.
fn rms_norm_3(x: Tensor<3>, weight: Tensor<1>) -> Tensor<3> {
    let d = x.dims()[2];
    let mean_sq = x.clone().powi_scalar(2).mean_dim(2) + RMS_EPS;
    (x * mean_sq.powf_scalar(-0.5)) * weight.reshape([1, 1, d])
}

pub struct Layer {
    pub input_layernorm: Tensor<1>,
    pub post_attention_layernorm: Tensor<1>,
    pub pre_feedforward_layernorm: Tensor<1>,
    pub post_feedforward_layernorm: Tensor<1>,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub q_norm: Tensor<1>,
    pub k_norm: Tensor<1>,
    pub mlp_gate: Linear,
    pub mlp_up: Linear,
    pub mlp_down: Linear,
    pub ple_gate: Linear,
    pub ple_proj: Linear,
    pub ple_norm: Tensor<1>,
    pub layer_scalar: Tensor<1>,
}

pub struct Model {
    pub embed_tokens: Tensor<2>,
    pub layers: Vec<Layer>,
    pub norm: Tensor<1>,
    pub ple_proj: Linear,
    pub ple_norm: Tensor<1>,
    pub embedding_projection: Linear,
    /// `[max_seq, head_dim]` cos/sin tables, one pair per layer type.
    pub cos_local: Tensor<2>,
    pub sin_local: Tensor<2>,
    pub cos_global: Tensor<2>,
    pub sin_global: Tensor<2>,
    pub max_seq: usize,
    pub gqa: GqaMode,
}

/// The checkpoint stores `Linear` weights as `[out, in]` (PyTorch convention);
/// burn's `Linear` multiplies `x @ weight` with `weight` shaped `[in, out]`, so
/// every 2-D weight is transposed on load. Doing it here rather than with an
/// adapter keeps it visible and one-time.
fn load_linear(st: &mut SafetensorsFile, prefix: &str, device: &Device) -> Result<Linear> {
    let w: Tensor<2> = read_tensor(st, &format!("{prefix}.weight"), device)?;
    Ok(Linear {
        weight: Param::from_tensor(w.swap_dims(0, 1)),
        bias: None,
    })
}

fn load_vec(st: &mut SafetensorsFile, name: &str, device: &Device) -> Result<Tensor<1>> {
    read_tensor(st, name, device)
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
    let (data, _) = st.read_f32(name)?;
    Ok(Tensor::from_data(TensorData::new(data, shape), device))
}

/// `inv_freq[i] = 1 / theta^(2i/dim)`; the source then does
/// `emb = cat((freqs, freqs), dim=-1)`, so the table is stored at full
/// `head_dim` width (the two halves are identical) and `rotate_half` rotates the
/// first half against the second. Storing it duplicated rather than half-width
/// keeps `apply_rope` a literal transcription of the reference.
fn rope_tables(theta: f64, dim: usize, max_seq: usize, device: &Device) -> (Tensor<2>, Tensor<2>) {
    let half = dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| (1.0 / theta.powf((2.0 * i as f64) / dim as f64)) as f32)
        .collect();
    let inv_freq: Tensor<1> = Tensor::from_data(TensorData::new(inv, [half]), device);
    let pos: Vec<f32> = (0..max_seq).map(|p| p as f32).collect();
    let pos: Tensor<1> = Tensor::from_data(TensorData::new(pos, [max_seq]), device);
    let freqs = pos.reshape([max_seq, 1]) * inv_freq.reshape([1, half]);
    let emb = Tensor::cat(vec![freqs.clone(), freqs], 1);
    (emb.clone().cos(), emb.sin())
}

/// `x * cos + rotate_half(x) * sin`, cos/sin shaped `[seq, head_dim]`.
fn apply_rope(x: Tensor<4>, cos: Tensor<2>, sin: Tensor<2>) -> Tensor<4> {
    let [_, _, seq, dim] = x.dims();
    let half = dim / 2;
    let cos = cos.slice([0..seq]).reshape([1, 1, seq, dim]);
    let sin = sin.slice([0..seq]).reshape([1, 1, seq, dim]);
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.clone().narrow(3, half, half);
    // rotate_half(x) = cat(-x2, x1)
    let rotated = Tensor::cat(vec![x2.neg(), x1], 3);
    x * cos + rotated * sin
}

impl Model {
    pub fn load(path: &str, device: &Device) -> Result<Self> {
        let mut st = SafetensorsFile::open(std::path::Path::new(path))?;
        const P: &str = "language_model";

        let embed_tokens: Tensor<2> =
            read_tensor(&mut st, &format!("{P}.embed_tokens.weight"), device)?;
        anyhow::ensure!(
            embed_tokens.dims() == [262_144, HIDDEN],
            "embed_tokens is {:?}, expected [262144, {HIDDEN}]",
            embed_tokens.dims()
        );

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let l = format!("{P}.layers.{i}");
            let q_proj = load_linear(&mut st, &format!("{l}.self_attn.q_proj"), device)?;
            let k_proj = load_linear(&mut st, &format!("{l}.self_attn.k_proj"), device)?;
            let v_proj = load_linear(&mut st, &format!("{l}.self_attn.v_proj"), device)?;
            let o_proj = load_linear(&mut st, &format!("{l}.self_attn.o_proj"), device)?;

            // Shape assertions per layer: exactly where a wrong local/global
            // head_dim split would go unnoticed until the cosine gate failed
            // for reasons nobody could attribute.
            let want_q = NUM_HEADS * head_dim_of(i);
            let want_kv = kv_heads_of(i) * head_dim_of(i);
            anyhow::ensure!(
                q_proj.weight.dims() == [HIDDEN, want_q]
                    && o_proj.weight.dims() == [want_q, HIDDEN]
                    && k_proj.weight.dims() == [HIDDEN, want_kv]
                    && v_proj.weight.dims() == [HIDDEN, want_kv],
                "layer {i} (global={}): q{:?} k{:?} v{:?} o{:?}, expected q[{HIDDEN},{want_q}] \
                 k/v[{HIDDEN},{want_kv}] o[{want_q},{HIDDEN}]",
                is_global_layer(i),
                q_proj.weight.dims(),
                k_proj.weight.dims(),
                v_proj.weight.dims(),
                o_proj.weight.dims()
            );

            layers.push(Layer {
                input_layernorm: load_vec(&mut st, &format!("{l}.input_layernorm.weight"), device)?,
                post_attention_layernorm: load_vec(
                    &mut st,
                    &format!("{l}.post_attention_layernorm.weight"),
                    device,
                )?,
                pre_feedforward_layernorm: load_vec(
                    &mut st,
                    &format!("{l}.pre_feedforward_layernorm.weight"),
                    device,
                )?,
                post_feedforward_layernorm: load_vec(
                    &mut st,
                    &format!("{l}.post_feedforward_layernorm.weight"),
                    device,
                )?,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm: load_vec(&mut st, &format!("{l}.self_attn.q_norm.weight"), device)?,
                k_norm: load_vec(&mut st, &format!("{l}.self_attn.k_norm.weight"), device)?,
                mlp_gate: load_linear(&mut st, &format!("{l}.mlp.gate_proj"), device)?,
                mlp_up: load_linear(&mut st, &format!("{l}.mlp.up_proj"), device)?,
                mlp_down: load_linear(&mut st, &format!("{l}.mlp.down_proj"), device)?,
                ple_gate: load_linear(
                    &mut st,
                    &format!("{l}.ple_block.per_layer_input_gate"),
                    device,
                )?,
                ple_proj: load_linear(
                    &mut st,
                    &format!("{l}.ple_block.per_layer_projection"),
                    device,
                )?,
                ple_norm: load_vec(
                    &mut st,
                    &format!("{l}.ple_block.post_per_layer_input_norm.weight"),
                    device,
                )?,
                layer_scalar: load_vec(&mut st, &format!("{l}.layer_scalar"), device)?,
            });
            let layer = layers.last().expect("just pushed");
            anyhow::ensure!(
                layer.input_layernorm.dims() == [HIDDEN]
                    && layer.post_attention_layernorm.dims() == [HIDDEN]
                    && layer.pre_feedforward_layernorm.dims() == [HIDDEN]
                    && layer.post_feedforward_layernorm.dims() == [HIDDEN]
                    && layer.q_norm.dims() == [head_dim_of(i)]
                    && layer.k_norm.dims() == [head_dim_of(i)]
                    && layer.ple_norm.dims() == [PLE_DIM]
                    && layer.layer_scalar.dims() == [1],
                "layer {i}: norm/scalar shapes disagree with the architecture \
                 (q_norm{:?} expected [{head_dim}] — a 512-wide q_norm on a sliding layer is \
                 the local/global split bug)",
                layer.q_norm.dims(),
                head_dim = head_dim_of(i)
            );
        }

        let norm = load_vec(&mut st, &format!("{P}.norm.weight"), device)?;
        anyhow::ensure!(norm.dims() == [HIDDEN], "norm.weight is {:?}", norm.dims());
        let ple_proj = load_linear(
            &mut st,
            &format!("{P}.ple.per_layer_model_projection"),
            device,
        )?;
        anyhow::ensure!(
            ple_proj.weight.dims() == [HIDDEN, NUM_LAYERS * PLE_DIM],
            "ple.per_layer_model_projection is {:?}, expected [{HIDDEN}, {}]",
            ple_proj.weight.dims(),
            NUM_LAYERS * PLE_DIM
        );
        let ple_norm = load_vec(
            &mut st,
            &format!("{P}.ple.per_layer_projection_norm.weight"),
            device,
        )?;
        // 512 -> 768. The vision and audio towers carry projections in other
        // files; the shape check keeps them apart.
        let embedding_projection =
            load_linear(&mut st, &format!("{P}.embedding_projection"), device)?;
        anyhow::ensure!(
            embedding_projection.weight.dims() == [HIDDEN, EMBED_DIM],
            "embedding_projection is {:?}, expected [{HIDDEN}, {EMBED_DIM}]",
            embedding_projection.weight.dims()
        );

        let max_seq = max_seq()?;
        let (cos_local, sin_local) = rope_tables(rope_theta_of(0), HEAD_DIM_LOCAL, max_seq, device);
        let (cos_global, sin_global) =
            rope_tables(rope_theta_of(5), HEAD_DIM_GLOBAL, max_seq, device);

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            ple_proj,
            ple_norm,
            embedding_projection,
            cos_local,
            sin_local,
            cos_global,
            sin_global,
            max_seq,
            gqa: GqaMode::from_env()?,
        })
    }

    /// Embed one padded batch. `ids` is `[batch, seq]`; `pad_mask` is
    /// `[batch, seq]` with **true = masked out** (the seam's contract, and
    /// burn's attention contract). Returns L2-normalized `[batch, 768]`.
    pub fn forward(&self, ids: Tensor<2, Int>, pad_mask: Tensor<2, Bool>) -> Result<Tensor<2>> {
        Ok(self.forward_tap(ids, pad_mask, &[])?.0)
    }

    /// Same as [`forward`], plus the `[batch, seq, hidden]` state AFTER each
    /// requested layer, then after the final norm ([`TAP_FINAL`]).
    ///
    /// Kept in the transcription, not bolted on later: this is the bisection
    /// tool. Any disagreement with a reference localizes to one layer instead
    /// of an end-to-end cosine shrug. An empty `taps` slice costs one
    /// comparison per layer; the tap path itself allocates only when asked.
    pub fn forward_tap(
        &self,
        ids: Tensor<2, Int>,
        pad_mask: Tensor<2, Bool>,
        taps: &[usize],
    ) -> Result<(Tensor<2>, Vec<(usize, Vec<f32>, Vec<usize>)>)> {
        let [batch, seq] = ids.dims();
        anyhow::ensure!(
            pad_mask.dims() == [batch, seq],
            "pad_mask shape {:?} does not match batch {batch} x seq {seq}",
            pad_mask.dims()
        );
        anyhow::ensure!(
            seq <= self.max_seq,
            "seq {seq} exceeds this port's RoPE tables ({}) — sized from the resolved token \
             limit in src/limits.rs (EGR_MAX_TOKENS). Raise the limit and reload, or chunk \
             shorter. This is a refusal, never a silent truncation.",
            self.max_seq
        );
        let device = self.embed_tokens.device();

        // Token embedding scaled by sqrt(hidden) —
        // `EmbeddingGemma2TextScaledWordEmbedding`.
        let embed_scale = (HIDDEN as f64).sqrt() as f32;
        let mut hidden: Tensor<3> = self
            .embed_tokens
            .clone()
            .select(0, ids.clone().reshape([batch * seq]))
            .reshape([batch, seq, HIDDEN])
            * embed_scale;

        // PLE, projection-only variant: no token-identity table in this model.
        // Projected ONCE here, then sliced per layer inside `forward_layer`.
        let ple_raw = self.ple_proj.forward(hidden.clone());
        let ple_scale = 1.0 / (HIDDEN as f64).sqrt() as f32;
        let ple: Tensor<4> = (ple_raw * ple_scale).reshape([batch, seq, NUM_LAYERS, PLE_DIM]);
        let ple = rms_norm_last4(ple, Some(self.ple_norm.clone()), PLE_DIM);

        // Mask inversion happens ONCE, here, in `band_mask`/`pad_mask`:
        // `build_band_mask` ORs the out-of-window band with the pad mask, and
        // `build_pad_mask` is the [batch,1,1,seq] view of the same tensor.
        let band_mask = build_band_mask(batch, seq, pad_mask.clone(), &device);
        // The 2-D mask is kept for the pooling weights; the 4-D view is what
        // attention consumes. `build_pad_mask` only reshapes (the polarity is
        // already true = masked out) — see its own doc.
        let pad_mask_2d = pad_mask;
        let pad_mask = build_pad_mask(batch, seq, pad_mask_2d.clone());

        let mut out: Vec<(usize, Vec<f32>, Vec<usize>)> = Vec::with_capacity(taps.len());

        for (i, layer) in self.layers.iter().enumerate() {
            hidden = self.forward_layer(layer, i, hidden, &ple, batch, seq, &band_mask, &pad_mask);
            if taps.contains(&i) {
                let dims = hidden.dims().to_vec();
                out.push((i, tap_data(hidden.clone(), i)?, dims));
            }
        }

        let hidden = rms_norm_3(hidden, self.norm.clone());

        if taps.contains(&TAP_FINAL) {
            let dims = hidden.dims().to_vec();
            out.push((TAP_FINAL, tap_data(hidden.clone(), TAP_FINAL)?, dims));
        }

        let projected = self.embedding_projection.forward(hidden);

        // Mean-pool over REAL tokens (the mask is true = masked, so the weight
        // is its complement), then L2-normalize. `embed_all` normalizes every
        // runtime's output too; doing it here keeps `forward` a complete answer
        // for the gate, and re-normalizing a unit vector is exact.
        //
        // The weights are derived ON DEVICE, not read back to the host: burn
        // stores Bool as `Bool(Native)` on flex but `Bool(U8)` on vulkan, so a
        // host round-trip (`try_to_vec::<bool>()`) panics with DTypeMismatch on
        // the GPU arm — observed 2026-11-17 on the first vulkan run of this
        // port. Staying on device is both portable and one less sync; it also
        // keeps the pooling inside the fused graph.
        let m3 = real_token_weights(batch, seq, pad_mask_2d);
        let summed = (projected * m3.clone()).sum_dim(1);
        let counts = m3.sum_dim(1);
        let pooled: Tensor<2> = (summed / counts).reshape([batch, EMBED_DIM]);
        let norm = pooled.clone().powi_scalar(2).sum_dim(1).powf_scalar(0.5);
        Ok((pooled / norm, out))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer(
        &self,
        layer: &Layer,
        idx: usize,
        hidden: Tensor<3>,
        ple: &Tensor<4>,
        batch: usize,
        seq: usize,
        band_mask: &Tensor<4, Bool>,
        pad_mask: &Tensor<4, Bool>,
    ) -> Tensor<3> {
        let head_dim = head_dim_of(idx);
        let kv_heads = kv_heads_of(idx);

        let residual = hidden.clone();
        let h = rms_norm_3(hidden, layer.input_layernorm.clone());

        let q = layer
            .q_proj
            .forward(h.clone())
            .reshape([batch, seq, NUM_HEADS, head_dim]);
        let k = layer
            .k_proj
            .forward(h.clone())
            .reshape([batch, seq, kv_heads, head_dim]);
        let v = layer
            .v_proj
            .forward(h)
            .reshape([batch, seq, kv_heads, head_dim]);

        // Per-head norms act on the last axis before RoPE. `v_norm` has no gain.
        let q = rms_norm_last4(q, Some(layer.q_norm.clone()), head_dim);
        let k = rms_norm_last4(k, Some(layer.k_norm.clone()), head_dim);
        let v = rms_norm_last4(v, None, head_dim);

        // -> [batch, heads, seq, head_dim]
        let q = q.swap_dims(1, 2);
        let k = k.swap_dims(1, 2);
        let v = v.swap_dims(1, 2);

        let (cos, sin) = if is_global_layer(idx) {
            (self.cos_global.clone(), self.sin_global.clone())
        } else {
            (self.cos_local.clone(), self.sin_local.clone())
        };
        let q = apply_rope(q, cos.clone(), sin.clone());
        let k = apply_rope(k, cos, sin);

        // `self.scaling = 1.0` in the source — no 1/sqrt(head_dim). `softcap`
        // is None and `is_causal` false: this is a bidirectional encoder.
        let opts = AttentionModuleOptions {
            scale: Some(1.0),
            softcap: None,
            is_causal: false,
        };
        let group = NUM_HEADS / kv_heads;
        let mask = if is_global_layer(idx) {
            pad_mask
        } else {
            band_mask
        };
        let attn = match self.gqa {
            GqaMode::Expand => {
                // Logged once per process: a plain eprintln! here would fire on
                // every layer of every forward, which is noise, not a signal.
                if group > 1 {
                    static GQA_NOTE: std::sync::Once = std::sync::Once::new();
                    GQA_NOTE.call_once(|| {
                        eprintln!(
                            "[gemma2_rt] GQA: expanding KV heads x{group} to match {NUM_HEADS} \
                             query heads (burn's attention requires equal head counts on CubeCL)"
                        );
                    });
                }
                let (k, v) = if group > 1 {
                    (expand_kv_heads(k, group), expand_kv_heads(v, group))
                } else {
                    (k, v)
                };
                attention(q, k, v, Some(mask.clone()), None, opts)
            }
            GqaMode::Grouped => attention_grouped(q, k, v, mask, opts, group),
        };

        let attn: Tensor<3> = attn
            .swap_dims(1, 2)
            .reshape([batch, seq, NUM_HEADS * head_dim]);
        let attn = layer.o_proj.forward(attn);
        let attn = rms_norm_3(attn, layer.post_attention_layernorm.clone());
        let hidden = residual + attn;

        let residual = hidden.clone();
        let h = rms_norm_3(hidden, layer.pre_feedforward_layernorm.clone());
        let gate = gelu_approximate(layer.mlp_gate.forward(h.clone()));
        let up = layer.mlp_up.forward(h);
        let ff = layer.mlp_down.forward(gate * up);
        let ff = rms_norm_3(ff, layer.post_feedforward_layernorm.clone());
        let hidden = residual + ff;

        // PLE block: the third residual sub-block.
        let residual = hidden.clone();
        let g = gelu_approximate(layer.ple_gate.forward(hidden));
        let slice: Tensor<3> = ple
            .clone()
            .slice([0..batch, 0..seq])
            .narrow(2, idx, 1)
            .reshape([batch, seq, PLE_DIM]);
        let p = layer.ple_proj.forward(g * slice);
        let p = rms_norm_3(p, layer.ple_norm.clone());
        let hidden = residual + p;

        hidden * layer.layer_scalar.clone().reshape([1, 1, 1])
    }
}

/// The `Grouped` GQA arm: one `attention` call per KV head over that head's
/// `group` query heads, concatenated back in order.
///
/// This is a different TILING of the same arithmetic (`expand_kv_heads` builds
/// one 4-head call; this builds `kv_heads` calls of `group` heads), so it
/// exercises the kernel's tile/split decisions rather than the GQA convention.
/// The convention itself is proven by the end-to-end gate against ORT and the
/// probe reference, which both use transformers' true GQA.
fn attention_grouped(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    mask: &Tensor<4, Bool>,
    opts: AttentionModuleOptions,
    group: usize,
) -> Tensor<4> {
    let [batch, _, seq, dim] = q.dims();
    let kv_heads = k.dims()[1];
    if group <= 1 {
        return attention(q, k, v, Some(mask.clone()), None, opts);
    }
    let mut parts = Vec::with_capacity(kv_heads);
    for i in 0..kv_heads {
        let qb = q.clone().narrow(1, i * group, group);
        // The one KV head this block reads, repeated to satisfy burn's equal
        // head-count requirement — the same repetition `expand_kv_heads` does,
        // just scoped to the block.
        let kb = expand_kv_heads(k.clone().narrow(1, i, 1), group);
        let vb = expand_kv_heads(v.clone().narrow(1, i, 1), group);
        parts.push(attention(qb, kb, vb, Some(mask.clone()), None, opts));
    }
    Tensor::cat(parts, 1).reshape([batch, kv_heads * group, seq, dim])
}

/// `[batch, 1, 1, seq]` view of the pad mask — **true = masked out**.
///
/// The caller's tensor already uses that polarity (the seam's contract), so this
/// function exists to reshape, not to invert. Inverting here as well is the
/// class of double-negation bug that yields plausible garbage, which is why
/// `tests::pad_mask_polarity_is_true_equals_masked` asserts the resulting bits.
fn build_pad_mask(batch: usize, seq: usize, mask: Tensor<2, Bool>) -> Tensor<4, Bool> {
    mask.reshape([batch, 1, 1, seq])
}

/// Symmetric band of radius `SLIDING_WINDOW`, `true` = masked out, OR'd with the
/// pad mask so pad positions never act as keys either.
fn build_band_mask(
    batch: usize,
    seq: usize,
    pad_mask: Tensor<2, Bool>,
    device: &Device,
) -> Tensor<4, Bool> {
    let mut data = vec![false; seq * seq];
    for q in 0..seq {
        for k in 0..seq {
            data[q * seq + k] = q.abs_diff(k) > SLIDING_WINDOW;
        }
    }
    let band: Tensor<4, Bool> = Tensor::from_data(TensorData::new(data, [1, 1, seq, seq]), device);
    band | pad_mask.reshape([batch, 1, 1, seq])
}

/// `[batch, seq, 1]` float weights: `1.0` where the token is REAL, `0.0` where
/// it is padded — the complement of the masked-out Bool mask.
///
/// On device, never through the host: burn's bool dtype is backend-dependent
/// (`Bool(Native)` on flex, `Bool(U8)` on vulkan), so a host round-trip is both
/// a device sync and a portability trap (it panicked on vulkan, 2026-11-17).
/// `true = masked out` in, `1 - mask` out — the same polarity, one negation,
/// stated once here.
fn real_token_weights(batch: usize, seq: usize, mask: Tensor<2, Bool>) -> Tensor<3> {
    let masked = mask.int().float();
    let real = masked.neg() + 1.0;
    real.reshape([batch, seq, 1])
}

fn tap_data(t: Tensor<3>, idx: usize) -> Result<Vec<f32>> {
    let data = t.into_data();
    data.try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("tap {idx} to_vec: {e:?}"))
}

#[cfg(test)]
mod tests;
