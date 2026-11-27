//! The burn runtime: embedding models on the fused Vulkan/GPU arm or on flex
//! (pure-Rust CPU).
//!
//! Compiled ONLY into `egr-gpu`, the binary that always links burn+cubecl
//! (`crates/egr-gpu/Cargo.toml` declares it unconditionally). The front end
//! `egr` links none of it and execs `egr-gpu`; `egr-core` reaches burn only
//! through the `provider` fn-pointer table.
//!
//! ## Dispatch, not a hard gate
//! This module is DISPATCH + the shared embed plumbing. Which decoder runs is
//! decided by the registry's `Pooling`, because pooling is the one property the
//! seam cannot derive and the one that identifies the architecture family here:
//!   * [`Pooling::LastToken`] -> `Qwen3Model` in this file (f2llm-80m);
//!   * [`Pooling::Mean`] -> [`super::gemma2_rt`] (EmbeddingGemma-2, 24-layer
//!     gemma2 with dual attention geometry, PLE blocks and an MRL output slice).
//! Anything else is a LOUD error naming both known arms, never a fallback: a
//! runtime that quietly ran the wrong decoder would produce finite, plausible,
//! wrong vectors.
//!
//! ## Architecture, verified against source, not the model card (Qwen3 arm)
//! Every number below was checked against two things: the official
//! `transformers` Qwen3 modeling source (main, fetched 2026-11-17) and the
//! tensor shapes in the checkpoint header. The header is the tiebreaker — a
//! config that disagrees with the weights cannot run.
//!
//! `codefuse-ai/F2LLM-v2-80M` (`config.json`: `Qwen3Model`):
//!   * 8 layers, hidden 320, FFN 2048, vocab 151936.
//!   * 16 query heads × head_dim 128 = 2048 (`q_proj [2048,320]`), 8 KV heads
//!     → `k/v_proj [1024,320]`. GQA group = 2.
//!   * `q_norm`/`k_norm` are per-head RMSNorms of width 128, applied AFTER the
//!     head reshape and BEFORE RoPE. `v_proj` has no norm.
//!   * RoPE is the plain (non-NeoX) scheme of this source: `rotate_half` =
//!     `cat(-x2, x1)`, `emb = cat(freqs, freqs)` at full head width, theta
//!     1e6, no scaling (`attention_scaling = 1.0`).
//!   * RMSNorm is `x * rsqrt(mean(x²) + eps) * weight` with eps 1e-6 INSIDE
//!     the mean — Qwen3's own definition, not gemma's `(1 + weight)`.
//!   * MLP is SwiGLU: `down(silu(gate(x)) * up(x))`.
//!   * Attention scaling is `head_dim^-0.5` (= 1/sqrt(128)), unlike gemma's
//!     flat 1.0.
//!   * Causal. Every layer is `full_attention` (no sliding window).
//!   * Pooling is LAST TOKEN and happens after the final norm — the model's own
//!     `1_Pooling/config.json` says `pooling_mode_lasttoken: true`.
//!
//! ## Why hand-written rather than an importer
//! burn-onnx dequantizes int8 operands to f32 before every matmul
//! (`qlinear_matmul.rs:96-100` in 0.22.1), which is fatter and slower than the
//! same file in ort; and safetensors carries weights, not a graph. The forward
//! is ~150 lines and it is the only way to keep the weights in a form burn can
//! actually consume (ADR-001 §4).
//!
//! ## What this port is NOT allowed to do
//! * Return a finite-but-wrong vector. The pooling row is `[row, len-1]` of the
//!   REAL ids — never `max_len-1`, which is padding for every short row in a
//!   batch (f2llm.rs's header documents that bug; it is the reason the pooling
//!   index is computed from `encodings`, not from the padded tensor).
//! * Silently degrade. A non-finite row, a shape mismatch, or a missing tensor
//!   is an error naming the tensor.
//!
//! Numerics: f32 throughout. The checkpoint is bf16 and BF16→f32 is exact, so
//! this is the fp32 reference path; the gate against ort's int8 path is
//! ADR-001 §8 gate 1 (>0.999 cosine) and is enforced by
//! `tests::burn_matches_the_f32_reference` and `egr --check-burn vs-ref`.

use anyhow::{Context, Result};
use burn::tensor::activation::silu;
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use tokenizers::Encoding;

use crate::burn_device::BurnDevice;
use crate::safetensors::SafetensorsFile;
use crate::infer::{
    BatchOutput, InferenceRuntime, LoadRequest, LoadedModel, LoadedScorer, Pooling, RuntimeKind,
};

// --- architecture constants, from the header + config.json -------------------
const HIDDEN: usize = 320;
const NUM_LAYERS: usize = 8;
const NUM_HEADS: usize = 16;
const NUM_KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const INTERMEDIATE: usize = 2048;
const VOCAB: usize = 151_936;
const RMS_EPS: f32 = 1e-6;
/// RoPE theta. `config.json: rope_theta` — 1e6, not the 1e4 llama default.
const ROPE_THETA: f64 = 1_000_000.0;

pub struct BurnRuntime;

impl InferenceRuntime for BurnRuntime {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::Burn
    }

    fn load(&self, req: &LoadRequest<'_>) -> Result<Box<dyn LoadedModel>> {
        let device_kind = BurnDevice::from_env()?;
        // Device first, then the line: see `BurnDevice::device` — a refused
        // Vulkan request must not announce a GPU it never opened.
        let device = device_kind.device()?;
        device_kind.announce();
        let path = req.weights.to_str().with_context(|| {
            format!("weight path is not valid UTF-8: {}", req.weights.display())
        })?;
        // Dispatch on POOLING: it is the one architectural property the seam
        // cannot derive from tensors, and the two decoders here differ in
        // everything else (depth, head geometry, causal vs bidirectional,
        // PLE blocks, output width). An unknown arm is named, never guessed.
        let model: Box<dyn LoadedModel> = match req.pooling {
            Pooling::LastToken => {
                let m = Qwen3Model::load(path, &device)?;
                anyhow::ensure!(
                    m.dim() == req.dim,
                    "burn loaded a dim-{} model from {}, expected {}",
                    m.dim(),
                    req.weights.display(),
                    req.dim
                );
                Box::new(BurnModel { model: m, device })
            }
            Pooling::Mean => {
                let m = super::gemma2_rt::Model::load(path, &device)?;
                let m = super::gemma2_seam::GemmaBurn::new(m, device.clone(), req.dim)?;
                Box::new(m)
            }
            other => anyhow::bail!(
                "the burn runtime serves last-token-pooled models (f2llm-80m) and mean-pooled \
                 gemma2 models (gemma-2-q8); `{}` declares {other:?} pooling, which has no burn \
                 arm. Supported: LastToken -> Qwen3Model, Mean -> gemma2_rt.",
                req.model_name
            ),
        };
        eprintln!(
            "[burn] {} loaded on device {} from {} (pooling {:?})",
            req.model_name,
            device_kind.as_str(),
            req.weights.display(),
            req.pooling
        );
        Ok(model)
    }

    /// The cross-encoder arm. Delegated to `modernbert_scorer` rather than
    /// dispatched on `pooling` in [`Self::load`]: a scorer is a different
    /// return type, so the seam already separates them (see `LoadedScorer`).
    fn load_scorer(&self, req: &LoadRequest<'_>) -> Result<Box<dyn LoadedScorer>> {
        super::modernbert_scorer::open(req)
    }
}

struct BurnModel {
    model: Qwen3Model,
    device: Device,
}

impl LoadedModel for BurnModel {
    fn dim(&self) -> u32 {
        self.model.dim()
    }

    fn kind(&self) -> RuntimeKind {
        RuntimeKind::Burn
    }

    fn embed(&mut self, encodings: &[Encoding]) -> Result<BatchOutput> {
        let batch = encodings.len();
        anyhow::ensure!(
            batch > 0,
            "burn runtime received an empty batch — the chunker must never emit empty text"
        );
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(1)
            .max(1);

        // The f32 readback is this port's HOST peak: `hidden` is
        // [batch, max_len, HIDDEN] f32. Measured failure: a padded batch asked
        // for 2,362,318,848 bytes and `into_data()` aborted the daemon process,
        // killing every resident model. Refuse the shape BEFORE any allocation
        // (`output_bytes` is pure arithmetic), and read back with
        // `try_into_vec_as` so a device-side failure is an Err as well.
        output_bytes(batch, max_len)?;

        // §2.5: the pooling index is THE silent-corruption risk in batched
        // inference. `len-1` is the last REAL token; `max_len-1` is a padding
        // position for every short row here.
        let mut ids = vec![0i64; batch * max_len];
        // `true` = real token. forward() turns this into the additive mask.
        let mut real: Vec<Vec<bool>> = vec![vec![false; max_len]; batch];
        let mut pool_idx = Vec::with_capacity(batch);
        for (row, enc) in encodings.iter().enumerate() {
            let row_ids = enc.get_ids();
            anyhow::ensure!(
                !row_ids.is_empty(),
                "empty encoding — the chunker must never emit empty text"
            );
            let base = row * max_len;
            for (col, id) in row_ids.iter().enumerate() {
                ids[base + col] = *id as i64;
                real[row][col] = true;
            }
            let last = row_ids
                .len()
                .checked_sub(1)
                .context("empty row in burn batch")?;
            pool_idx.push((row, last));
        }
        anyhow::ensure!(
            max_len <= self.model.max_seq,
            "sequence length {max_len} exceeds the burn port's RoPE table ({}). This is a \
             soft cap in the port, not a model limit — raise MAX_SEQ in src/infer/burn_rt.rs \
             if a real workload needs it.",
            self.model.max_seq
        );

        let ids_t: Tensor<2, Int> =
            Tensor::from_data(TensorData::new(ids, [batch, max_len]), &self.device);
        let mask_t: Tensor<2, Bool> = Tensor::from_data(
            TensorData::new(
                real.iter().flatten().map(|b| !*b).collect::<Vec<bool>>(),
                [batch, max_len],
            ),
            &self.device,
        );

        let hidden = self.model.forward(ids_t, mask_t)?;
        let vals: Vec<f32> = hidden
            .try_into_vec_as::<f32>()
            .map_err(|e| anyhow::anyhow!("decode burn output: {e}"))?;

        let mut out = Vec::with_capacity(batch);
        let mut nonfinite = 0usize;
        for (row, last) in pool_idx {
            let base = (row * max_len + last) * HIDDEN;
            let v = vals[base..base + HIDDEN].to_vec();
            if !v.iter().all(|x| x.is_finite()) {
                nonfinite += 1;
                continue;
            }
            out.push(v);
        }
        anyhow::ensure!(
            nonfinite == 0,
            "{nonfinite} embedding(s) came back non-finite from the burn runtime — refusing to \
             write NaN into the index (SPEC §2.5). Report the chunk that triggered it."
        );
        Ok(BatchOutput { vectors: out })
    }
}

// ---------------------------------------------------------------------------
// The Qwen3 decoder
// ---------------------------------------------------------------------------

struct Layer {
    input_layernorm: Tensor<1>,
    post_attention_layernorm: Tensor<1>,
    q_proj: Tensor<2>,
    k_proj: Tensor<2>,
    v_proj: Tensor<2>,
    o_proj: Tensor<2>,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
    gate_proj: Tensor<2>,
    up_proj: Tensor<2>,
    down_proj: Tensor<2>,
}

struct Qwen3Model {
    embed_tokens: Tensor<2>,
    layers: Vec<Layer>,
    norm: Tensor<1>,
    /// `[max_seq, head_dim]` cos/sin tables; both halves of RoPE's
    /// `cat(freqs, freqs)` are present, so `apply_rope` is a literal
    /// transcription of the reference rather than a half-width trick.
    cos: Tensor<2>,
    sin: Tensor<2>,
    max_seq: usize,
}

impl Qwen3Model {
    fn dim(&self) -> u32 {
        HIDDEN as u32
    }

    /// Load from safetensors, asserting every shape against the header's own
    /// declaration. A wrong architecture fails HERE with the tensor that
    /// decided it, not later in a cosine gate nobody can attribute.
    fn load(path: &str, device: &Device) -> Result<Self> {
        let mut st = SafetensorsFile::open(std::path::Path::new(path))?;

        let embed_tokens: Tensor<2> = read_tensor(&mut st, "embed_tokens.weight", device)?;
        expect2("embed_tokens.weight", &embed_tokens, [VOCAB, HIDDEN])?;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let l = format!("layers.{i}");
            let q_proj: Tensor<2> =
                read_tensor(&mut st, &format!("{l}.self_attn.q_proj.weight"), device)?;
            let k_proj: Tensor<2> =
                read_tensor(&mut st, &format!("{l}.self_attn.k_proj.weight"), device)?;
            let v_proj: Tensor<2> =
                read_tensor(&mut st, &format!("{l}.self_attn.v_proj.weight"), device)?;
            let o_proj: Tensor<2> =
                read_tensor(&mut st, &format!("{l}.self_attn.o_proj.weight"), device)?;
            // Checkpoint layout is `[out, in]` (PyTorch convention). The
            // forward multiplies `x @ w`, so every 2-D weight is transposed
            // ONCE here — visible, one-time, and verified by the shape asserts.
            let q_proj = q_proj.swap_dims(0, 1);
            let k_proj = k_proj.swap_dims(0, 1);
            let v_proj = v_proj.swap_dims(0, 1);
            let o_proj = o_proj.swap_dims(0, 1);
            expect2("q_proj", &q_proj, [HIDDEN, NUM_HEADS * HEAD_DIM])?;
            expect2("k_proj", &k_proj, [HIDDEN, NUM_KV_HEADS * HEAD_DIM])?;
            expect2("v_proj", &v_proj, [HIDDEN, NUM_KV_HEADS * HEAD_DIM])?;
            expect2("o_proj", &o_proj, [NUM_HEADS * HEAD_DIM, HIDDEN])?;

            let gate_proj: Tensor<2> =
                read_tensor(&mut st, &format!("{l}.mlp.gate_proj.weight"), device)?;
            let up_proj: Tensor<2> =
                read_tensor(&mut st, &format!("{l}.mlp.up_proj.weight"), device)?;
            let down_proj: Tensor<2> =
                read_tensor(&mut st, &format!("{l}.mlp.down_proj.weight"), device)?;
            let gate_proj = gate_proj.swap_dims(0, 1);
            let up_proj = up_proj.swap_dims(0, 1);
            let down_proj = down_proj.swap_dims(0, 1);
            expect2("gate_proj", &gate_proj, [HIDDEN, INTERMEDIATE])?;
            expect2("up_proj", &up_proj, [HIDDEN, INTERMEDIATE])?;
            expect2("down_proj", &down_proj, [INTERMEDIATE, HIDDEN])?;

            layers.push(Layer {
                input_layernorm: read_vec(&mut st, &format!("{l}.input_layernorm.weight"), device)?,
                post_attention_layernorm: read_vec(
                    &mut st,
                    &format!("{l}.post_attention_layernorm.weight"),
                    device,
                )?,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                // per-head RMSNorm, width = head_dim (NOT hidden)
                q_norm: read_vec(&mut st, &format!("{l}.self_attn.q_norm.weight"), device)?,
                k_norm: read_vec(&mut st, &format!("{l}.self_attn.k_norm.weight"), device)?,
                gate_proj,
                up_proj,
                down_proj,
            });
            let layer = layers.last().expect("just pushed");
            expect1("input_layernorm", &layer.input_layernorm, [HIDDEN])?;
            expect1(
                "post_attention_layernorm",
                &layer.post_attention_layernorm,
                [HIDDEN],
            )?;
            expect1("q_norm", &layer.q_norm, [HEAD_DIM])?;
            expect1("k_norm", &layer.k_norm, [HEAD_DIM])?;
        }

        let norm: Tensor<1> = read_vec(&mut st, "norm.weight", device)?;
        expect1("norm.weight", &norm, [HIDDEN])?;

        // RoPE tables sized to the token cap in force (≤ 40960). Building them
        // for the whole positional ceiling would be 40960 × 128 × 4 B × 2 =
        // 42 MB of tables for a 2048-token run; sized to the cap they are 2 MB.
        let max_seq = max_seq_for_rope();
        let (cos, sin) = rope_tables(max_seq, device);

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            cos,
            sin,
            max_seq,
        })
    }

    /// `ids` is `[batch, seq]`; `pad_mask` is `true` for PADDING (burn's
    /// attention contract: `true` = masked out). Returns `[batch, seq, HIDDEN]`
    /// — the caller pools, because only it knows the real lengths.
    fn forward(&self, ids: Tensor<2, Int>, pad_mask: Tensor<2, Bool>) -> Result<Tensor<3>> {
        let [batch, seq] = ids.dims();
        let device = ids.device();

        // Token embedding. Qwen3 does NOT scale by sqrt(hidden) (that is
        // gemma-2's `ScaledWordEmbedding`); copying that line here would shift
        // every logit and still produce finite vectors.
        let mut hidden: Tensor<3> = self
            .embed_tokens
            .clone()
            .select(0, ids.reshape([batch * seq]))
            .reshape([batch, seq, HIDDEN]);

        let causal = causal_mask(seq, &device);
        let mask = causal
            | pad_mask
                .reshape([batch, 1, 1, seq])
                .expand([batch, 1, seq, seq]);

        let group = NUM_HEADS / NUM_KV_HEADS;
        for layer in &self.layers {
            let residual = hidden.clone();
            let h = rms_norm(hidden, layer.input_layernorm.clone(), HIDDEN);

            let q =
                matmul(h.clone(), layer.q_proj.clone()).reshape([batch, seq, NUM_HEADS, HEAD_DIM]);
            let k = matmul(h.clone(), layer.k_proj.clone()).reshape([
                batch,
                seq,
                NUM_KV_HEADS,
                HEAD_DIM,
            ]);
            let v = matmul(h, layer.v_proj.clone()).reshape([batch, seq, NUM_KV_HEADS, HEAD_DIM]);

            // Per-head norm on the head axis BEFORE RoPE (Qwen3 applies
            // q_norm/k_norm to the reshaped `[.., heads, head_dim]` tensor).
            let q = rms_norm(q, layer.q_norm.clone(), HEAD_DIM).swap_dims(1, 2);
            let k = rms_norm(k, layer.k_norm.clone(), HEAD_DIM).swap_dims(1, 2);
            let v = v.swap_dims(1, 2);

            let q = apply_rope(q, self.cos.clone(), self.sin.clone(), seq);
            let k = apply_rope(k, self.cos.clone(), self.sin.clone(), seq);

            // GQA: repeat each KV head `group` times. `cat` over narrow slices
            // keeps the arithmetic identical to `repeat_interleave` and is
            // cheap (2 narrows per head over small [b,1,s,d] tensors).
            let (k, v) = if group > 1 {
                (repeat_kv(k, group), repeat_kv(v, group))
            } else {
                (k, v)
            };

            let scores = q.matmul(k.swap_dims(2, 3)) * (HEAD_DIM as f32).powf(-0.5);
            let scores = scores.mask_fill(mask.clone(), f32::NEG_INFINITY);
            let probs = burn::tensor::activation::softmax(scores, 3);
            let attn = probs.matmul(v);

            let attn: Tensor<3> = attn
                .swap_dims(1, 2)
                .reshape([batch, seq, NUM_HEADS * HEAD_DIM]);
            let attn = matmul(attn, layer.o_proj.clone());

            let hidden2 = residual + attn;

            let residual = hidden2.clone();
            let h = rms_norm(hidden2, layer.post_attention_layernorm.clone(), HIDDEN);
            let gate = silu(matmul(h.clone(), layer.gate_proj.clone()));
            let up = matmul(h, layer.up_proj.clone());
            let ff = matmul(gate * up, layer.down_proj.clone());
            hidden = residual + ff;
        }

        Ok(rms_norm(hidden, self.norm.clone(), HIDDEN))
    }
}

/// `[..., hidden] @ [hidden, out] -> [..., out]`.
///
/// burn's `matmul` requires BOTH operands at the same rank (it has no implicit
/// broadcast), so the 3-D activation is flattened to `[batch*seq, hidden]`,
/// multiplied, and reshaped back. That is the same arithmetic the reference's
/// batched matmul performs and it keeps the weight a plain `[hidden, out]`.
fn matmul(x: Tensor<3>, w: Tensor<2>) -> Tensor<3> {
    let [b, s, h] = x.dims();
    let out = w.dims()[1];
    x.reshape([b * s, h]).matmul(w).reshape([b, s, out])
}

/// Repeat each KV head `group` times along the head axis (GQA). burn's flex
/// attention broadcasts instead of panicking, but the CubeCL scheduler derives
/// output shape from both operands, so an explicit expansion is the shape that
/// is correct on every backend — and it is what `repeat_interleave` does in the
/// reference. Doing it explicitly also keeps this forward portable to the GPU
/// lane without a rewrite.
fn repeat_kv(x: Tensor<4>, group: usize) -> Tensor<4> {
    let [b, heads, s, d] = x.dims();
    let mut parts = Vec::with_capacity(heads * group);
    for h in 0..heads {
        let one = x.clone().narrow(1, h, 1);
        for _ in 0..group {
            parts.push(one.clone());
        }
    }
    Tensor::cat(parts, 1).reshape([b, heads * group, s, d])
}

/// RMSNorm over the LAST axis, Qwen3's definition: eps inside the mean, weight
/// multiplied (no `1 + weight`; that is gemma-1).
fn rms_norm<const D: usize>(x: Tensor<D>, weight: Tensor<1>, dim: usize) -> Tensor<D> {
    let mean_sq = (x.clone() * x.clone()).mean_dim(D - 1) + RMS_EPS;
    // `powf(-0.5)` rather than `rsqrt`: the reference comment notes pow is what
    // matches the published numerics, and this port exists to match them.
    let normed = x * mean_sq.powf_scalar(-0.5);
    normed
        * weight.reshape({
            let mut shape = [1usize; D];
            shape[D - 1] = dim;
            shape
        })
}

/// `inv_freq[i] = 1 / theta^(2i/dim)`, `emb = cat(freqs, freqs)` at FULL head
/// width, so `rotate_half` rotates the first half against the second.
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

/// `x * cos + rotate_half(x) * sin`, with cos/sin `[seq, head_dim]`.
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

/// Causal mask, `true` = masked out: position `k` is invisible to query `q`
/// when `k > q`.
///
/// Built from ARANGE arithmetic, not a host-side `Vec<Vec<bool>>`, because the
/// mask is `[seq, seq]` — at the 2048-token cap a host loop is 4M bools per
/// forward. One comparison, one broadcast.
fn causal_mask(seq: usize, device: &Device) -> Tensor<4, Bool> {
    let idx: Tensor<1, Int> = Tensor::arange(0..seq as i64, device);
    let rows = idx.clone().reshape([seq, 1]);
    let cols = idx.reshape([1, seq]);
    // `cols > rows` is the strictly-upper triangle.
    (cols.greater(rows)).reshape([1, 1, seq, seq])
}

/// RoPE table length. Tied to the token cap so a 2048-token run does not build
/// 42 MB of tables it cannot use; `embed` refuses a longer sequence with the
/// arithmetic rather than indexing out of bounds.
fn max_seq_for_rope() -> usize {
    crate::limits::resolve(crate::ceremony::Kind::F2llm)
        .ok()
        .flatten()
        .map(|l| l.token_limit)
        .unwrap_or(crate::limits::DEFAULT_TOKEN_LIMIT)
        .max(16)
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
    // Streamed: a whole raw f16/bf16 twin of the 160 MB embedding table would
    // sit beside its f32 self at load. Small tensors still take `read_f32`.
    let (data, _) = st.read_f32_streamed(name)?;
    Ok(Tensor::from_data(TensorData::new(data, shape), device))
}

fn read_vec(st: &mut SafetensorsFile, name: &str, device: &Device) -> Result<Tensor<1>> {
    read_tensor(st, name, device)
}

/// Shape asserts. Two concrete helpers instead of a generic: burn reports dims
/// by value (`[usize; D]`), so a trait shim would have to allocate to hand back
/// a slice — and this is the hot-path-free load stage, where clarity wins.
fn expect2(name: &str, t: &Tensor<2>, want: [usize; 2]) -> Result<()> {
    let got = t.dims();
    anyhow::ensure!(
        got == want,
        "{name}: shape {got:?}, expected {want:?} — the checkpoint is not the architecture \
         this port implements (8 layers / hidden 320 / 16 q-heads / 8 kv-heads / head_dim 128)"
    );
    Ok(())
}

fn expect1(name: &str, t: &Tensor<1>, want: [usize; 1]) -> Result<()> {
    let got = t.dims();
    anyhow::ensure!(
        got == want,
        "{name}: shape {got:?}, expected {want:?} — the checkpoint is not the architecture \
         this port implements"
    );
    Ok(())
}

/// Largest f32 readback this port will allocate on the HOST.
///
/// 1 GiB is not a device limit: a forward whose output does not fit here is
/// already a shape bug (the attention-unit budget caps `batch x max_len²`), and
/// the measured failure was a 2.36 GB readback aborting the WHOLE daemon. The
/// cap turns that into a per-request Err, which the daemon survives.
const MAX_OUTPUT_BYTES: usize = 1 << 30;

/// Host-side readback bytes for a `[batch, max_len, HIDDEN]` f32 output.
///
/// Pure arithmetic, so it runs before any allocation. Overflow is an Err, never
/// a wrap: `batch * max_len * HIDDEN * 4` with a hostile shape would otherwise
/// pass a saturating check and allocate something small (or nothing).
fn output_bytes(batch: usize, max_len: usize) -> Result<usize> {
    let bytes = batch
        .checked_mul(max_len)
        .and_then(|n| n.checked_mul(HIDDEN))
        .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "burn output shape {batch}x{max_len}x{HIDDEN} overflows usize — refusing"
            )
        })?;
    anyhow::ensure!(
        bytes <= MAX_OUTPUT_BYTES,
        "refusing a burn forward whose f32 readback is {bytes} bytes \
         ({batch}x{max_len}x{HIDDEN}) — cap is {MAX_OUTPUT_BYTES}. A padded batch with one \
         long row is the usual cause (cap `batch x seq²` before the forward); lower \
         EGR_ATTENTION_UNITS or the chunk cap."
    );
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::numerics;

    /// Dispatch must be decided by POOLING and must name BOTH known arms when it
    /// refuses. This runs without any artifact on disk: the unknown-pooling arm
    /// is reached before a path is opened, so the test proves the message
    /// without needing a 542 MB model.
    #[test]
    fn unknown_pooling_names_both_supported_arms() {
        let req = LoadRequest {
            weights: std::path::Path::new("/nonexistent/model.safetensors"),
            model_name: "some-model",
            dim: 8,
            pooling: Pooling::Hash,
            graph: crate::infer::GraphInputs {
                position_ids: false,
                zero_multimodal: false,
            },
            output: "sentence_embedding",
        };
        let err = BurnRuntime
            .load(&req)
            .err()
            .expect("hash pooling has no burn arm");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("LastToken") && msg.contains("Mean"),
            "the refusal must name both known arms: {msg}"
        );
        assert!(
            msg.contains("some-model"),
            "the refusal must name the model that asked: {msg}"
        );
    }

    /// `EGR_BURN_DEVICE` must accept the one documented spelling and refuse
    /// junk AND the removed CPU arm — `flex` is not a device any more, and
    /// quietly accepting it would bring back a CPU run labelled as the GPU
    /// seat.
    #[test]
    fn burn_device_parser_is_explicit() {
        assert_eq!(BurnDevice::parse("vulkan"), Some(BurnDevice::Vulkan));
        assert_eq!(BurnDevice::parse(" GPU "), Some(BurnDevice::Vulkan));
        assert_eq!(BurnDevice::parse("vulcan"), None);
        assert_eq!(BurnDevice::parse("flex"), None, "flex was removed as a device");
        assert_eq!(BurnDevice::parse("cpu"), None, "ORT owns the CPU seat");
        assert_eq!(BurnDevice::parse(""), None);
    }

    /// An oversized readback must be a REFUSAL before anything is allocated:
    /// the measured failure was `into_data()` aborting the whole daemon on a
    /// 2,362,318,848-byte output, taking every resident model with it.
    #[test]
    fn an_oversized_readback_is_refused_not_allocated() {
        // 512 x 2048 x 320 x 4 = 1.34 GiB, the shape class a padded batch
        // produces when one row is long.
        let err = output_bytes(512, 2048).expect_err("over the 1 GiB cap");
        let msg = format!("{err:#}");
        assert!(msg.contains("refusing a burn forward"), "{msg}");
        assert!(
            msg.contains(&MAX_OUTPUT_BYTES.to_string()),
            "the cap must be named: {msg}"
        );
        // A normal forward is allowed, with the arithmetic spelled out.
        assert_eq!(output_bytes(8, 512).unwrap(), 8 * 512 * HIDDEN * 4);
        // Overflow must be an Err, never a wrapped small number.
        assert!(output_bytes(usize::MAX, 2).is_err());
    }

    /// The same guard through the real `embed` path, with a real model. Ignored
    /// because it needs the 160 MB safetensors and a Vulkan adapter; the shape
    /// it refuses is safe to construct BECAUSE the guard runs before the ids
    /// tensor — ~13 MB of encodings and nothing on the device.
    #[test]
    #[ignore = "requires models/f2llm80/model.safetensors and a Vulkan adapter"]
    fn an_oversized_request_returns_err_instead_of_aborting() {
        let spec = crate::models::registry::by_cli_name("f2llm").expect("f2llm");
        let device = BurnDevice::Vulkan.device().expect("a Vulkan device");
        let weights = spec
            .weights_for(&spec.dir(), RuntimeKind::Burn)
            .expect("burn weights for f2llm");
        let model = Qwen3Model::load(weights.to_str().expect("utf-8 path"), &device)
            .expect("load f2llm through burn");
        let mut model = BurnModel { model, device };
        let one = Encoding::new(
            vec![0u32; 2048],
            vec![0u32; 2048],
            vec![String::new(); 2048],
            vec![None; 2048],
            vec![(0usize, 0usize); 2048],
            vec![0u32; 2048],
            vec![1u32; 2048],
            Vec::new(),
            Default::default(),
        );
        let batch = vec![one; 512];
        let err = model
            .embed(&batch)
            .expect_err("an oversized forward must be an Err, not an abort");
        let msg = format!("{err:#}");
        assert!(msg.contains("refusing a burn forward"), "{msg}");
    }

    /// ADR-001 §8 gate 1, as a test: the burn forward against the f32 reference
    /// vectors generated by `bench/f2llm-burn/qwen3_ref.py` from the same
    /// safetensors and the SAME token ids, so the two sides share no tokenizer
    /// or wiring.
    ///
    /// Deliberately NOT `vs-ort`: measured 2026-11-17 the int8 ONNX export sits
    /// 0.937-0.972 from f32 on this corpus, so a 0.999 tolerance against ort
    /// would demand that a correct f32 port reproduce quantization error. The
    /// ort comparison is reported by `egr --check-burn vs-ort`, which is
    /// informational for exactly that reason.
    ///
    /// `#[ignore]` because it needs the 160 MB safetensors; it is the gate a
    /// burn change must be run against by hand or in CI with the artifact
    /// present.
    #[test]
    #[ignore = "requires models/f2llm80/model.safetensors (160 MB)"]
    fn burn_matches_the_f32_reference() {
        let spec = crate::models::registry::by_cli_name("f2llm").expect("f2llm");
        let golden_path = egr_core::repo_root()
            .join("bench/f2llm-burn/f2llm-f32-ref.json");
        let raw = std::fs::read_to_string(&golden_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", golden_path.display()));
        let doc = crate::proto::parse(&raw).expect("parse golden reference");
        let arr = |k: &str| -> Vec<crate::proto::Value> {
            doc.as_obj()
                .and_then(|o| o.iter().find(|(n, _)| n == k).map(|(_, v)| v))
                .and_then(|v| v.as_arr())
                .unwrap_or_else(|| panic!("golden reference has no array `{k}`"))
                .to_vec()
        };
        let golden = arr("ref");
        let ids = arr("ids");
        assert_eq!(golden.len(), ids.len());
        assert!(golden.len() >= 20, "the gate wants at least 20 texts");

        let rt = BurnRuntime;
        let weights = spec
            .weights_for(&spec.dir(), RuntimeKind::Burn)
            .expect("burn weights for f2llm");
        let mut model = rt
            .load(&LoadRequest {
                weights: &weights,
                model_name: spec.name,
                dim: spec.dim,
                pooling: spec.pooling,
                graph: spec.graph,
                output: "last_hidden_state",
            })
            .expect("load f2llm through burn");

        let mut worst = (0usize, f32::INFINITY);
        for (i, cell) in golden.iter().enumerate() {
            let want: Vec<f32> = cell
                .as_arr()
                .expect("golden row")
                .iter()
                .map(|v| v.as_f64().expect("number") as f32)
                .collect();
            let row_ids: Vec<u32> = ids[i]
                .as_arr()
                .expect("id row")
                .iter()
                .map(|v| v.as_f64().expect("id") as u32)
                .collect();
            // One forward per text: the reference is per-text, and a batch would
            // add padding the reference does not model.
            let n = row_ids.len();
            let enc = tokenizers::Encoding::new(
                row_ids,
                vec![0; n],
                Vec::new(),
                Vec::new(),
                vec![(0, 0); n],
                Vec::new(),
                vec![1; n],
                Vec::new(),
                Default::default(),
            );
            let out = model.embed(&[enc]).expect("forward");
            let c = numerics::cosine(&want, &out.vectors[0]).expect("comparable");
            if c < worst.1 {
                worst = (i, c);
            }
        }
        assert!(
            worst.1 >= numerics::GATE_MIN_COSINE,
            "burn vs f32 reference: min cosine {:.7} at text {} < gate {:.4}",
            worst.1,
            worst.0,
            numerics::GATE_MIN_COSINE
        );
        eprintln!(
            "burn vs f32: min cosine {:.7} over {} texts",
            worst.1,
            golden.len()
        );
    }
}
