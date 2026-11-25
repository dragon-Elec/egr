//! The ort runtime: onnxruntime behind [`InferenceRuntime`].
//!
//! This is the f2llm forward moved out of `f2llm.rs` unchanged in numerics —
//! same three graph inputs, same position_ids, the same NaN refusal — so that
//! the burn port has something to be compared against op-for-op. What it no
//! longer owns is *policy*: batching, ordering, normalisation and truncation
//! evidence live in `infer::embed_all`, which is why an ort run and a burn run
//! differ only in the kernel.
//!
//! Scope: [`Pooling::LastToken`] and [`Pooling::GraphVector`] models. Gemma's
//! graph-pooled + MRL-truncating session keeps its own dedicated path in
//! `embedder.rs`; pretending this generic loader covers it would mean
//! reimplementing a graph's pooling semantics in Rust, which is exactly the
//! class of silent divergence this seam exists to prevent. A request for it
//! fails naming the reason.

use anyhow::{Context, Result};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use tokenizers::Encoding;

use crate::infer::{
    BatchOutput, InferenceRuntime, LoadRequest, LoadedModel, LoadedScorer, Pooling, RuntimeKind,
    ScoredOutput,
};

/// The shared ort environment. One per process (`src/ortenv.rs`): ort permits
/// exactly one successful `init().build()`, and the daemon plus a probe both
/// hold sessions.
fn env() -> &'static ort::environment::Environment {
    crate::ortenv::shared()
}

/// Intra-op threads. Same policy the backends used before the split (measured:
/// 6 is the plateau on the 12400F, 12 was slower), so the default build's
/// numbers stay comparable with every earlier measurement.
fn intra_threads() -> usize {
    match std::env::var("EGR_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(n) => n.clamp(1, 32),
        None => (std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .div_ceil(2))
        .clamp(1, 8),
    }
}

pub struct OrtRuntime;

impl InferenceRuntime for OrtRuntime {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::Ort
    }

    fn load(&self, req: &LoadRequest<'_>) -> Result<Box<dyn LoadedModel>> {
        anyhow::ensure!(
            matches!(req.pooling, Pooling::LastToken | Pooling::GraphVector),
            "the generic ort runtime serves last-token-pooled models and graph-pooled \
             vector models; `{}` declares {:?} pooling and keeps its dedicated session \
             path (embedder.rs)",
            req.model_name,
            req.pooling
        );
        anyhow::ensure!(
            !req.graph.zero_multimodal,
            "`{}` declares mandatory multimodal graph inputs; the generic runtime does not \
             feed them — its dedicated path does",
            req.model_name
        );

        let mut sb = Session::builder(env())
            .map_err(|e| anyhow::anyhow!("session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("opt level: {e}"))?
            .with_intra_threads(intra_threads())
            .map_err(|e| anyhow::anyhow!("intra threads: {e}"))?;
        let session = sb
            .commit_from_file(req.weights)
            .map_err(|e| anyhow::anyhow!("load {}: {e}", req.weights.display()))?;

        Ok(Box::new(OrtModel {
            // ort requires the Environment to outlive its Sessions; the
            // process-long singleton does, so this handle is a marker only.
            session,
            dim: req.dim as usize,
            position_ids: req.graph.position_ids,
            pooling: req.pooling,
            output: req.output,
        }))
    }

    /// The cross-encoder arm. Kept in this file (not a separate module) because
    /// it shares the session policy above — same environment singleton, same
    /// thread count — so an ort-vs-ort comparison of scorer and embedder is
    /// not secretly a comparison of two ORT configurations.
    fn load_scorer(&self, req: &LoadRequest<'_>) -> Result<Box<dyn LoadedScorer>> {
        anyhow::ensure!(
            req.pooling == Pooling::GraphScalar,
            "`{}` declares {:?} pooling; the pair scorer serves graph-scalar models \
             (cross-encoders) only, and a vector model must go through the embedder path",
            req.model_name,
            req.pooling
        );
        anyhow::ensure!(
            !req.graph.position_ids,
            "`{}` declares a `position_ids` graph input, which the pair-scorer path does not \
             feed — hs1's export takes only input_ids/attention_mask. Route this model through \
             the embedder path instead.",
            req.model_name
        );
        let mut sb = Session::builder(env())
            .map_err(|e| anyhow::anyhow!("session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("opt level: {e}"))?
            .with_intra_threads(intra_threads())
            .map_err(|e| anyhow::anyhow!("intra threads: {e}"))?;
        // `commit_from_file` on the small graph alone: the weights live in
        // `model.onnx.data` beside it and ORT resolves the external-data
        // reference relative to the graph's own path, so the pair must not be
        // split or copied.
        let session = sb
            .commit_from_file(req.weights)
            .map_err(|e| anyhow::anyhow!("load scorer {}: {e}", req.weights.display()))?;
        Ok(Box::new(OrtScorer {
            session,
            output: req.output,
        }))
    }
}

struct OrtModel {
    session: Session,
    dim: usize,
    position_ids: bool,
    pooling: Pooling,
    output: &'static str,
}

impl LoadedModel for OrtModel {
    fn dim(&self) -> u32 {
        self.dim as u32
    }

    fn kind(&self) -> RuntimeKind {
        RuntimeKind::Ort
    }

    fn embed(&mut self, encodings: &[Encoding]) -> Result<BatchOutput> {
        let batch = encodings.len();
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(1)
            .max(1);

        // Truncation evidence is computed in `infer::embed_all` for BOTH
        // runtimes, so identical input reports identical evidence.
        let mut ids = vec![0i64; batch * max_len];
        let mut mask = vec![0i64; batch * max_len];
        let mut pos = vec![0i64; batch * max_len];
        // §2.5: the pooling index is the one silent-corruption risk in batched
        // inference. `len-1` is the last REAL token; `max_len-1` would be a pad
        // position for every short row in the batch.
        let mut pool_idx = Vec::with_capacity(batch);
        for (row, enc) in encodings.iter().enumerate() {
            let row_ids = enc.get_ids();
            let row_mask = enc.get_attention_mask();
            anyhow::ensure!(
                row_ids.len() == row_mask.len(),
                "tokenizer produced mismatched ids/mask lengths"
            );
            anyhow::ensure!(
                !row_ids.is_empty(),
                "empty encoding — the chunker must never emit empty text"
            );
            let base = row * max_len;
            for col in 0..row_ids.len() {
                ids[base + col] = row_ids[col] as i64;
                mask[base + col] = row_mask[col] as i64;
                pos[base + col] = col as i64;
            }
            let last = row_ids.len().checked_sub(1).context("empty row in batch")?;
            pool_idx.push((row, last));
        }

        let ids_arr =
            ndarray::Array2::<i64>::from_shape_vec((batch, max_len), ids).context("ids shape")?;
        let mask_arr =
            ndarray::Array2::<i64>::from_shape_vec((batch, max_len), mask).context("mask shape")?;

        let outputs = if self.position_ids {
            let pos_arr = ndarray::Array2::<i64>::from_shape_vec((batch, max_len), pos)
                .context("position shape")?;
            let inputs = ort::inputs![
                "input_ids" => Tensor::from_array(ids_arr).context("ids tensor")?,
                "attention_mask" => Tensor::from_array(mask_arr).context("mask tensor")?,
                "position_ids" => Tensor::from_array(pos_arr).context("position tensor")?,
            ];
            self.session.run(inputs).context("ort inference")?
        } else {
            let inputs = ort::inputs![
                "input_ids" => Tensor::from_array(ids_arr).context("ids tensor")?,
                "attention_mask" => Tensor::from_array(mask_arr).context("mask tensor")?,
            ];
            self.session.run(inputs).context("ort inference")?
        };

        let hidden = outputs[self.output]
            .try_extract_tensor::<f32>()
            .with_context(|| format!("extract {}", self.output))?;
        let shape = hidden.0.to_vec();
        let data = hidden.1;

        // PASS-THROUGH: the graph already pooled and normalised (potion's
        // Gather -> masked ReduceSum -> ReduceL2). Re-pooling `[batch, dim]` as
        // if it were `[batch, seq, dim]` would average each vector's own
        // components — right shape, wrong meaning, no error.
        if self.pooling == Pooling::GraphVector {
            anyhow::ensure!(
                shape.len() == 2 && shape[0] as usize == batch && shape[1] as usize == self.dim,
                "unexpected {} shape {shape:?}, expected [{batch},{}] — a graph-pooled \
                 export emits one vector per row",
                self.output,
                self.dim
            );
            let mut out = Vec::with_capacity(batch);
            for row in 0..batch {
                let v: Vec<f32> = data[row * self.dim..(row + 1) * self.dim].to_vec();
                anyhow::ensure!(
                    v.iter().all(|x| x.is_finite()),
                    "graph-pooled row {row} from the ort runtime is non-finite — refusing \
                     to hand it on (SPEC §2.5)"
                );
                out.push(v);
            }
            return Ok(BatchOutput { vectors: out });
        }

        anyhow::ensure!(
            shape.len() == 3
                && shape[0] as usize == batch
                && shape[1] as usize == max_len
                && shape[2] as usize == self.dim,
            "unexpected {} shape {shape:?}, expected [{batch},{max_len},{}]",
            self.output,
            self.dim
        );

        // Pool at [row, last_real]. Normalisation happens in `embed_all` (one
        // definition for every runtime); a non-finite row is refused HERE
        // because only the runtime knows which row it came from.
        let mut out = Vec::with_capacity(batch);
        let mut nonfinite = 0usize;
        for (row, last) in pool_idx {
            let base = (row * max_len + last) * self.dim;
            let v: Vec<f32> = data[base..base + self.dim].to_vec();
            if !v.iter().all(|x| x.is_finite()) {
                nonfinite += 1;
                continue;
            }
            out.push(v);
        }
        anyhow::ensure!(
            nonfinite == 0,
            "{nonfinite} embedding(s) came back non-finite from the ort runtime — refusing to \
             write NaN into the index (SPEC §2.5). Report the chunk that triggered it."
        );
        Ok(BatchOutput { vectors: out })
    }
}

/// hs1 / any cross-encoder: `input_ids` + `attention_mask` in, one logit per
/// PAIR out (`[batch, 1]`).
///
/// No `position_ids`: ModernBERT's `sans_pos` config uses no learned position
/// table and the export does not declare the input — feeding it would fail the
/// session. No pooling either: `classifier_pooling: cls` happens inside the
/// graph, which is why the output is already `[batch, 1]`.
struct OrtScorer {
    session: Session,
    output: &'static str,
}

impl LoadedScorer for OrtScorer {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::Ort
    }

    fn score(&mut self, encodings: &[Encoding]) -> Result<ScoredOutput> {
        let batch = encodings.len();
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(1)
            .max(1);

        let mut ids = vec![0i64; batch * max_len];
        let mut mask = vec![0i64; batch * max_len];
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
            for col in 0..row_ids.len() {
                ids[base + col] = row_ids[col] as i64;
                mask[base + col] = row_mask[col] as i64;
            }
        }

        let ids_arr =
            ndarray::Array2::<i64>::from_shape_vec((batch, max_len), ids).context("ids shape")?;
        let mask_arr =
            ndarray::Array2::<i64>::from_shape_vec((batch, max_len), mask).context("mask shape")?;
        let inputs = ort::inputs![
            "input_ids" => Tensor::from_array(ids_arr).context("ids tensor")?,
            "attention_mask" => Tensor::from_array(mask_arr).context("mask tensor")?,
        ];
        let outputs = self.session.run(inputs).context("scorer inference")?;
        let logits = outputs[self.output]
            .try_extract_tensor::<f32>()
            .with_context(|| format!("extract {}", self.output))?;
        let shape = logits.0.to_vec();
        let data = logits.1;
        // One scalar per pair, NOT a class distribution: a `[batch, N]` shape
        // with N > 1 means the export changed task head and ranking by column
        // 0 would be a silent lie about which number ordered the results.
        anyhow::ensure!(
            shape == [batch as i64, 1],
            "unexpected {} shape {shape:?}, expected [{batch},1] — a pair scorer emits one \
             logit per pair",
            self.output
        );
        let scores: Vec<f32> = data.to_vec();
        anyhow::ensure!(
            scores.len() == batch,
            "scorer returned {} scores for {batch} pair(s)",
            scores.len()
        );
        Ok(ScoredOutput { scores })
    }
}
