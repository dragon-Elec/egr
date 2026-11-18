//! Hand-written EmbeddingGemma-2 text tower, ported op-for-op from
//! `transformers/models/embedding_gemma2/modeling_embedding_gemma2.py` (935 lines,
//! main branch, fetched 2026-11-16) and `tf-gemma4.py` for shared pieces.
//!
//! ## Why hand-written rather than burn-onnx
//! The ONNX graph cannot be imported by burn-onnx 0.22: it contains
//! `RotaryEmbedding` (unsupported op) and `MatMulNBits` (unlisted), so the
//! exported blob is a dead end for a burn-native path.
//!
//! ## Architecture as verified against that source (NOT as the brief described)
//! Each of these was checked against the modeling file and/or the tensor shapes
//! in the checkpoint header, not inferred:
//!
//! * 24 layers, hidden 512, FFN 2048, 4 query heads.
//! * `head_dim` is **256** on sliding layers, **512** on full layers
//!   (`per_layer_config` covers 5/11/17/23); KV heads 2 and 1 respectively.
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
//!   `per_layer_projection` -> RMSNorm -> residual add).
//! * Then `hidden_states *= layer_scalar` (layer 0 holds 0.3906, so this is a
//!   real trained scalar, not the `ones` the init code writes).
//! * `q_norm`/`k_norm` (with gain) and `v_norm` (gain-free) act per head *after*
//!   the head reshape and *before* RoPE.
//! * RoPE theta 10_000 on sliding layers, 1_000_000 on full layers, with the
//!   dimension taken from that layer's own `head_dim`.
//! * Activation is `gelu_pytorch_tanh` -> `gelu_approximate` in burn.
//! * Output: final RMSNorm -> `embedding_projection` (512->768); pooling and
//!   L2 normalization happen after the projection (the source comment notes
//!   per-token projection is equivalent to projecting after mean pooling).

use burn::module::Param;
use burn::nn::Linear;
use burn::tensor::activation::gelu_approximate;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};

use crate::loader::SafetensorsFile;

pub const HIDDEN: usize = 512;
pub const NUM_LAYERS: usize = 24;
pub const NUM_HEADS: usize = 4;
pub const HEAD_DIM_LOCAL: usize = 256;
pub const HEAD_DIM_GLOBAL: usize = 512;
pub const KV_HEADS_LOCAL: usize = 2;
pub const KV_HEADS_GLOBAL: usize = 1;
pub const PLE_DIM: usize = 512;
pub const EMBED_DIM: usize = 768;

/// Sentinel layer index for the tap taken after the final RMSNorm, before the
/// 512->768 projection. Chosen far above `NUM_LAYERS` so it can never collide
/// with a real layer index.
pub const TAP_FINAL: usize = usize::MAX;
pub const RMS_EPS: f32 = 1e-6;
/// Inclusive radius, from the config docstring: `abs(q - kv) <= 512`.
pub const SLIDING_WINDOW: usize = 512;
/// RoPE tables are built once for this many positions; queries are capped here.
pub const MAX_SEQ: usize = 1024;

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

/// A layer is `full_attention` when `(idx + 1) % 6 == 0`, i.e. 5, 11, 17, 23.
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
    /// `[MAX_SEQ, head_dim/2]` cosine tables, one pair per layer type.
    pub cos_local: Tensor<2>,
    pub sin_local: Tensor<2>,
    pub cos_global: Tensor<2>,
    pub sin_global: Tensor<2>,
}

/// The checkpoint stores `Linear` weights as `[out, in]` (PyTorch convention);
/// burn's `Linear` multiplies `x @ weight` with `weight` shaped `[in, out]`, so
/// every 2-D weight is transposed on load. Doing it here rather than with an
/// adapter keeps it visible and one-time.
fn load_linear(st: &mut SafetensorsFile, prefix: &str, device: &Device) -> Result<Linear, String> {
    let w: Tensor<2> = st.read_tensor(&format!("{prefix}.weight"), device)?;
    Ok(Linear {
        weight: Param::from_tensor(w.swap_dims(0, 1)),
        bias: None,
    })
}

fn load_vec(st: &mut SafetensorsFile, name: &str, device: &Device) -> Result<Tensor<1>, String> {
    st.read_tensor(name, device)
}

/// `inv_freq[i] = 1 / theta^(2i/dim)`; the source then does
/// `emb = cat((freqs, freqs), dim=-1)`, so the table is stored at full
/// `head_dim` width (the two halves are identical) and `rotate_half` rotates the
/// first half against the second. Storing it duplicated rather than half-width
/// keeps `apply_rope` a literal transcription of the reference.
fn rope_tables(theta: f64, dim: usize, device: &Device) -> (Tensor<2>, Tensor<2>) {
    let half = dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| (1.0 / theta.powf((2.0 * i as f64) / dim as f64)) as f32)
        .collect();
    let inv_freq: Tensor<1> = Tensor::from_data(TensorData::new(inv, [half]), device);
    let pos: Vec<f32> = (0..MAX_SEQ).map(|p| p as f32).collect();
    let pos: Tensor<1> = Tensor::from_data(TensorData::new(pos, [MAX_SEQ]), device);
    let freqs = pos.reshape([MAX_SEQ, 1]) * inv_freq.reshape([1, half]);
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
    pub fn load(path: &str, device: &Device) -> Result<Self, String> {
        let mut st = SafetensorsFile::open(path)?;
        const P: &str = "language_model";

        let embed_tokens: Tensor<2> =
            st.read_tensor(&format!("{P}.embed_tokens.weight"), device)?;
        if embed_tokens.dims() != [262_144, HIDDEN] {
            return Err(format!(
                "embed_tokens is {:?}, expected [262144, {HIDDEN}]",
                embed_tokens.dims()
            ));
        }

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let l = format!("{P}.layers.{i}");
            let q_proj = load_linear(&mut st, &format!("{l}.self_attn.q_proj"), device)?;
            let k_proj = load_linear(&mut st, &format!("{l}.self_attn.k_proj"), device)?;
            let v_proj = load_linear(&mut st, &format!("{l}.self_attn.v_proj"), device)?;
            let o_proj = load_linear(&mut st, &format!("{l}.self_attn.o_proj"), device)?;

            // Shape assertions per layer: this is exactly the place where a
            // wrong local/global head_dim split would go unnoticed until the
            // cosine gate failed for reasons nobody could attribute.
            let want_q = NUM_HEADS * head_dim_of(i);
            let want_kv = kv_heads_of(i) * head_dim_of(i);
            if q_proj.weight.dims() != [HIDDEN, want_q]
                || o_proj.weight.dims() != [want_q, HIDDEN]
                || k_proj.weight.dims() != [HIDDEN, want_kv]
                || v_proj.weight.dims() != [HIDDEN, want_kv]
            {
                return Err(format!(
                    "layer {i} (global={}): q{:?} k{:?} v{:?} o{:?}, expected q[{HIDDEN},{want_q}] \
                     k/v[{HIDDEN},{want_kv}] o[{want_q},{HIDDEN}]",
                    is_global_layer(i),
                    q_proj.weight.dims(),
                    k_proj.weight.dims(),
                    v_proj.weight.dims(),
                    o_proj.weight.dims()
                ));
            }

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
        }

        let norm = load_vec(&mut st, &format!("{P}.norm.weight"), device)?;
        let ple_proj = load_linear(
            &mut st,
            &format!("{P}.ple.per_layer_model_projection"),
            device,
        )?;
        let ple_norm = load_vec(
            &mut st,
            &format!("{P}.ple.per_layer_projection_norm.weight"),
            device,
        )?;
        // 512 -> 768. The vision and audio towers also carry projections in
        // this file; the shape check keeps them apart.
        let embedding_projection =
            load_linear(&mut st, &format!("{P}.embedding_projection"), device)?;
        if embedding_projection.weight.dims() != [HIDDEN, EMBED_DIM] {
            return Err(format!(
                "embedding_projection is {:?}, expected [{HIDDEN}, {EMBED_DIM}]",
                embedding_projection.weight.dims()
            ));
        }
        if ple_proj.weight.dims() != [HIDDEN, NUM_LAYERS * PLE_DIM] {
            return Err(format!(
                "ple.per_layer_model_projection is {:?}, expected [{HIDDEN}, {}]",
                ple_proj.weight.dims(),
                NUM_LAYERS * PLE_DIM
            ));
        }

        let (cos_local, sin_local) = rope_tables(rope_theta_of(0), HEAD_DIM_LOCAL, device);
        let (cos_global, sin_global) = rope_tables(rope_theta_of(5), HEAD_DIM_GLOBAL, device);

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
        })
    }

    /// Embed one padded batch. `ids` is `[batch, seq]`, `pad_mask` is
    /// `[batch][seq]` with `true` for real tokens. Returns L2-normalized
    /// `[batch, 768]`.
    pub fn forward(
        &self,
        ids: Tensor<2, Int>,
        pad_mask: &[Vec<bool>],
    ) -> Result<Tensor<2>, String> {
        Ok(self.forward_tap(ids, pad_mask, &[])?.0)
    }

    /// Same as [`forward`], but also returns the `[batch, seq, hidden]` hidden
    /// state AFTER each requested layer index, then after the final norm.
    ///
    /// This exists so a port can be bisected one layer at a time against a
    /// reference instead of debugged as a 24-layer stack. `taps` are layer
    /// indices (0-based, meaning "after layer i has run"); the final entry is
    /// keyed `TAP_FINAL` and is taken after `norm`, before the 512->768
    /// projection and pooling.
    ///
    /// Kept separate from `forward` so the hot path allocates nothing extra:
    /// an empty `taps` slice costs one comparison per layer.
    pub fn forward_tap(
        &self,
        ids: Tensor<2, Int>,
        pad_mask: &[Vec<bool>],
        taps: &[usize],
    ) -> Result<(Tensor<2>, Vec<(usize, Vec<f32>, Vec<usize>)>), String> {
        let [batch, seq] = ids.dims();
        if pad_mask.len() != batch || pad_mask.iter().any(|r| r.len() != seq) {
            return Err(format!(
                "pad_mask shape {:?} does not match batch {batch} x seq {seq}",
                pad_mask.iter().map(|r| r.len()).collect::<Vec<_>>()
            ));
        }
        if seq > MAX_SEQ {
            return Err(format!(
                "seq {seq} exceeds precomputed RoPE tables ({MAX_SEQ}); raise MAX_SEQ"
            ));
        }
        let device = self.embed_tokens.device();

        // Token embedding scaled by sqrt(hidden) — `EmbeddingGemma2TextScaledWordEmbedding`.
        let embed_scale = (HIDDEN as f64).sqrt() as f32;
        let mut hidden: Tensor<3> = self
            .embed_tokens
            .clone()
            .select(0, ids.clone().reshape([batch * seq]))
            .reshape([batch, seq, HIDDEN])
            * embed_scale;

        // PLE, projection-only variant: no token-identity table in this model.
        let ple_raw = self.ple_proj.forward(hidden.clone());
        let ple_scale = 1.0 / (HIDDEN as f64).sqrt() as f32;
        let ple: Tensor<4> = (ple_raw * ple_scale).reshape([batch, seq, NUM_LAYERS, PLE_DIM]);
        let ple = rms_norm_last4(ple, Some(self.ple_norm.clone()), PLE_DIM);

        let band_mask = build_band_mask(batch, seq, pad_mask, &device);
        let pad_mask_t = build_pad_mask(batch, seq, pad_mask, &device);

        let mut out: Vec<(usize, Vec<f32>, Vec<usize>)> = Vec::with_capacity(taps.len());

        for (i, layer) in self.layers.iter().enumerate() {
            hidden =
                self.forward_layer(layer, i, hidden, &ple, batch, seq, &band_mask, &pad_mask_t);
            if taps.contains(&i) {
                let dims = hidden.dims().to_vec();
                let data: Vec<f32> = hidden
                    .clone()
                    .into_data()
                    .to_vec::<f32>()
                    .map_err(|e| format!("tap {i} to_vec: {e:?}"))?;
                out.push((i, data, dims));
            }
        }

        let hidden = rms_norm_3(hidden, self.norm.clone());

        if taps.contains(&TAP_FINAL) {
            let dims = hidden.dims().to_vec();
            let data: Vec<f32> = hidden
                .clone()
                .into_data()
                .to_vec::<f32>()
                .map_err(|e| format!("tap final to_vec: {e:?}"))?;
            out.push((TAP_FINAL, data, dims));
        }

        let projected = self.embedding_projection.forward(hidden);

        // Mean-pool over real tokens, then L2-normalize.
        let m: Vec<f32> = pad_mask
            .iter()
            .flatten()
            .map(|b| if *b { 1.0 } else { 0.0 })
            .collect();
        let m: Tensor<2> = Tensor::from_data(TensorData::new(m, [batch, seq]), &device);
        let m3 = m.reshape([batch, seq, 1]);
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

        // GQA expansion, once per process (see `expand_kv_heads`). Logged with
        // `Once` because it fires on every layer of every forward if left as a
        // plain eprintln! — that is telemetry noise, not a weird-path signal.
        let group = NUM_HEADS / kv_heads;
        let (k, v) = if group > 1 {
            static GQA_NOTE: std::sync::Once = std::sync::Once::new();
            GQA_NOTE.call_once(|| {
                eprintln!(
                    "[model] GQA: expanding KV heads x{group} to match {NUM_HEADS} query heads \
                     (burn's attention requires equal head counts on CubeCL)"
                );
            });
            (expand_kv_heads(k, group), expand_kv_heads(v, group))
        } else {
            (k, v)
        };

        let mask = if is_global_layer(idx) {
            pad_mask
        } else {
            band_mask
        };
        let attn = attention(
            q,
            k,
            v,
            Some(mask.clone()),
            None,
            AttentionModuleOptions {
                // `self.scaling = 1.0` in the source — no 1/sqrt(head_dim).
                scale: Some(1.0),
                softcap: None,
                is_causal: false,
            },
        );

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

/// Symmetric band of radius `SLIDING_WINDOW`, `true` = masked out (burn's flex
/// contract), intersected with the padding mask so pad positions never act as
/// keys either.
fn build_band_mask(
    batch: usize,
    seq: usize,
    pad_mask: &[Vec<bool>],
    device: &Device,
) -> Tensor<4, Bool> {
    let mut data = vec![false; seq * seq];
    for q in 0..seq {
        for k in 0..seq {
            data[q * seq + k] = q.abs_diff(k) > SLIDING_WINDOW;
        }
    }
    let band: Tensor<4, Bool> = Tensor::from_data(TensorData::new(data, [1, 1, seq, seq]), device);
    band | build_pad_mask(batch, seq, pad_mask, device)
}

/// `true` = masked out, padding only.
fn build_pad_mask(
    batch: usize,
    seq: usize,
    pad_mask: &[Vec<bool>],
    device: &Device,
) -> Tensor<4, Bool> {
    let mut data = vec![false; batch * seq];
    for b in 0..batch {
        for s in 0..seq {
            data[b * seq + s] = !pad_mask[b][s];
        }
    }
    let m: Tensor<2, Bool> = Tensor::from_data(TensorData::new(data, [batch, seq]), device);
    m.reshape([batch, 1, 1, seq])
}
