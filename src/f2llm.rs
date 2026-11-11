//! F2LLM-v2-80M backend: Qwen3-architecture embedder, int8 ONNX via ort.
//!
//! Artifact: locally built from the official fp32 export
//! (`optimum-cli export onnx --task feature-extraction`), then
//! dynamic-int8 quantized per-channel on MatMul + Gather (77 MB), then
//! two safety edits applied and verified at build time:
//!
//!   1. **NaN-guard removal** — the HF export carries `IsNaN → Where`
//!      after every softmax (a full-grid `[B,H,S,S]` select that costs
//!      ~66 ms/batch and inflates peak RSS ~290 MB). It only fires on a
//!      fully-masked attention row, which cannot occur in causal attention
//!      (row 0 always attends to itself). Verified bit-identical to 1.2e-07.
//!   2. **`-inf` → `-1e4` sentinel** — keeps the degenerate-row case finite
//!      (a masked row then yields uniform weights instead of NaN) at zero
//!      node cost. Measured: 5.96e-08 vs the unedited export, and it is
//!      *faster* than `-inf` (1935 vs 1903 tok/s) because ORT avoids its
//!      inf-handling paths.
//!
//! Differences from GemmaEmbedder that the code must honour (SPEC §5):
//!   - **last-token pooling** (model's own `1_Pooling/config.json` says
//!     `pooling_mode_lasttoken: true`); mean pooling would be wrong here.
//!     The pooled row is `[row, len-1]` — NEVER `[row, S-1]`, which is a
//!     padding position in a batched call and yields finite-but-wrong
//!     vectors with no error (REVIEW-r8 auditor's top bucketing risk).
//!   - three graph inputs (`input_ids`, `attention_mask`, `position_ids`);
//!     no multimodal towers.
//!   - 320-dim output, no MRL truncation (the model is already this small).
//!
//! Batching: length-sorted buckets. Attention cost is O(S²) per row, so a
//! batch padded to the longest chunk bills every row at that length; sorting
//! by length and packing dense buckets measured 852 → 1521 tok/s on the
//! probe corpus. Order is preserved via the sort permutation.

use anyhow::{Context, Result};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::embedder::Embedder;

/// Model output width — fixed by the architecture, not a config value.
/// `pub(crate)` because a daemon client needs the width to name the socket and
/// validate responses without loading the model (`remote::identity`).
pub(crate) const F2LLM_DIM: usize = 320;
/// Tokenizer truncation ceiling. Chunks are capped well below this by the
/// chunker; the guard exists so no pathological chunk can spin a 40k-token
/// inference (the config ships `max_position_embeddings: 40960`).
const F2LLM_MAX_TOKENS: usize = 2048;

pub struct F2llmEmbedder {
    /// Dropped after the Session's lifetime in every path; ort requires the
    /// Environment to outlive Sessions (UB otherwise).
    #[allow(dead_code)]
    env: ort::environment::Environment,
    session: Session,
    tokenizer: Tokenizer,
    model_id: String,
    dim: u32,
    /// Attention-unit budget: batch_rows × max_len² caps the transient
    /// `[B,H,S,S]` fp32 score buffers. 1M units ≈ ≤0.7 GB peak (measured).
    max_attention_units: usize,
    /// Query instruction prefix (F2LLM card: `Instruct: <task>\nQuery: <q>`).
    query_task: String,
    /// Document ceremony: "" = raw (card default), "file" = basename
    /// prefix, "parent" = last two path components.
    ///
    /// Default is `file`, not raw — measured, not assumed. The card says
    /// documents should be encoded raw; on our corpus the filename prefix
    /// wins end-to-end through egr: 22/26 vs 19/26 semantic recall@10
    /// (44 chunks, 26 semantic queries). Code filenames carry real signal
    /// (`retry.rs`, `k8s.yaml`) that a 320-dim code-specialist model uses.
    /// Raw remains reachable via EGR_DOC_TITLE="" for A/B runs.
    doc_title: String,
}

fn env_attention_units() -> usize {
    std::env::var("EGR_ATTENTION_UNITS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1_000_000)
}

impl F2llmEmbedder {
    /// Load the artifacts, returning the embedder and the session/tokenizer
    /// split of the load cost. Same contract as
    /// [`crate::embedder::GemmaEmbedder::open_in_timed`]: the split is
    /// telemetry (§2.5) and deliberately outside the `Embedder` trait.
    pub fn open_in_timed(dir: &std::path::Path) -> Result<(Self, crate::embedder::LoadTimings)> {
        let mut timing = crate::embedder::LoadTimings::default();
        let onnx = dir.join("model_int8.onnx");
        let tok_path = dir.join("tokenizer.json");
        for f in [&onnx, &tok_path] {
            anyhow::ensure!(
                f.is_file(),
                "F2LLM artifact missing: {} — see models/f2llm80/README",
                f.display()
            );
        }

        let model_id = crate::embedder::model_id_for(dir, &onnx)?;

        let t_session = std::time::Instant::now();
        // ONE ort environment per process, shared with every other backend
        // (`egr quick` holds potion and this backend simultaneously — ort
        // permits exactly one successful `init().build()` per process, see
        // src/ortenv.rs). Cloned Arc; the process-long leak outlives `self`.
        let env: ort::environment::Environment = crate::ortenv::shared().clone();
        // Same session policy as the gemma backend (AFT-proven): Level3,
        // half the cores capped at 8. Measured on the 12400F: 6 threads is
        // the plateau (12 was slower), so the cap is doing real work.
        let threads = match std::env::var("EGR_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(n) => n.clamp(1, 32),
            None => (std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .div_ceil(2))
            .clamp(1, 8),
        };
        let mut sb = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("opt level: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("intra threads: {e}"))?;
        let session = sb
            .commit_from_file(&onnx)
            .map_err(|e| anyhow::anyhow!("load {}: {e}", onnx.display()))?;
        timing.session_load_ms = t_session.elapsed().as_millis() as u64;

        let t_tokenizer = std::time::Instant::now();
        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", tok_path.display()))?;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: F2LLM_MAX_TOKENS,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("set truncation: {e}"))?;
        timing.tokenizer_load_ms = t_tokenizer.elapsed().as_millis() as u64;

        Ok((Self {
            env,
            session,
            tokenizer,
            model_id,
            dim: F2LLM_DIM as u32,
            max_attention_units: env_attention_units(),
            query_task: std::env::var("EGR_QUERY_TASK")
                .unwrap_or_else(|_| "code retrieval".to_string()),
            doc_title: std::env::var("EGR_DOC_TITLE").unwrap_or_else(|_| "file".to_string()),
        }, timing))
    }

    /// One inference over one length-homogeneous batch. Returns one unit
    /// vector per row, last-token pooled.
    fn infer(&mut self, encodings: &[tokenizers::Encoding]) -> Result<Vec<Vec<f32>>> {
        let batch = encodings.len();
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(1)
            .max(1);

        let truncated = encodings
            .iter()
            .filter(|e| e.get_ids().len() >= F2LLM_MAX_TOKENS)
            .count();
        if truncated > 0 {
            eprintln!(
                "warning: {truncated} chunk(s) hit the {F2LLM_MAX_TOKENS}-token limit and \
                 were truncated (SPEC §9.8) — consider smaller chunks"
            );
        }

        let mut ids = vec![0i64; batch * max_len];
        let mut mask = vec![0i64; batch * max_len];
        let mut pos = vec![0i64; batch * max_len];
        // §2.5: the pooling index is the one silent-corruption risk in
        // batched inference. `len-1` is the last REAL token; `max_len-1`
        // would be a pad position for every short row in the batch.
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
            let last = row_ids
                .len()
                .checked_sub(1)
                .context("empty row in f2llm batch")?;
            pool_idx.push((row, last));
        }

        let ids_arr = ndarray::Array2::<i64>::from_shape_vec((batch, max_len), ids)
            .context("ids shape")?;
        let mask_arr = ndarray::Array2::<i64>::from_shape_vec((batch, max_len), mask)
            .context("mask shape")?;
        let pos_arr = ndarray::Array2::<i64>::from_shape_vec((batch, max_len), pos)
            .context("position shape")?;

        let inputs = ort::inputs![
            "input_ids" => Tensor::from_array(ids_arr).context("ids tensor")?,
            "attention_mask" => Tensor::from_array(mask_arr).context("mask tensor")?,
            "position_ids" => Tensor::from_array(pos_arr).context("position tensor")?,
        ];
        let outputs = self.session.run(inputs).context("f2llm inference")?;
        let hidden = outputs["last_hidden_state"]
            .try_extract_tensor::<f32>()
            .context("extract last_hidden_state")?;
        let shape = hidden.0.to_vec();
        let data = hidden.1;
        anyhow::ensure!(
            shape.len() == 3
                && shape[0] as usize == batch
                && shape[1] as usize == max_len
                && shape[2] as usize == F2LLM_DIM,
            "unexpected last_hidden_state shape {shape:?}, expected [{batch},{max_len},{F2LLM_DIM}]"
        );

        let mut out = Vec::with_capacity(batch);
        let mut nonfinite = 0usize;
        for (row, last) in pool_idx {
            let base = (row * max_len + last) * F2LLM_DIM;
            let mut v: Vec<f32> = data[base..base + F2LLM_DIM].to_vec();
            // §2.5: the graph's NaN guard was removed for speed (see module
            // docs). It is provably dead for our inputs, but "provably" is a
            // claim, not a measurement — so a non-finite vector is a hard
            // error here instead of a silently poisoned index.
            if !v.iter().all(|x| x.is_finite()) {
                nonfinite += 1;
                continue;
            }
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            anyhow::ensure!(norm > 0.0, "degenerate zero-norm embedding at row {row}");
            for x in &mut v {
                *x /= norm;
            }
            out.push(v);
        }
        anyhow::ensure!(
            nonfinite == 0,
            "{nonfinite} embedding(s) came back non-finite — refusing to write NaN into the \
             index (SPEC §2.5). This means the removed NaN guard WAS load-bearing for this \
             input; report the chunk that triggered it."
        );
        Ok(out)
    }
}

impl Embedder for F2llmEmbedder {
    fn dim(&self) -> u32 {
        self.dim
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn chunk_input(&self, path: &str, body: &str) -> String {
        // F2LLM's card says documents are encoded raw for asymmetric
        // retrieval. Measured on our corpus, though, a `title:` prefix
        // scores HIGHER on raw vector recall (22/26 vs 18/26 over 44
        // chunks) — the filename carries real signal for code search.
        // EGR_DOC_TITLE=parent opts into that; default stays raw
        // (spec-faithful) until the harness decides which wins end-to-end.
        if self.doc_title.is_empty() {
            return body.to_string();
        }
        let p = std::path::Path::new(path);
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        let title = match (
            p.parent().and_then(|d| d.file_name()).and_then(|s| s.to_str()),
            p.file_name().and_then(|s| s.to_str()),
        ) {
            (Some(dir), Some(file)) if self.doc_title == "parent" => {
                format!("{dir}/{file}")
            }
            _ => name.to_string(),
        };
        format!("title: {title} | text: {body}")
    }
    fn query_input(&self, query: &str) -> String {
        // Exact card format: "Instruct: {task}\nQuery: {query}". The space
        // after `Query:` is part of the template; the newline is not
        // preceded by one.
        format!("Instruct: {}\nQuery: {query}", self.query_task)
    }
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let encodings = self
            .tokenizer
            .encode_batch(refs, true)
            .map_err(|e| anyhow::anyhow!("tokenize batch: {e}"))?;

        // Length buckets: sort by token count so each inference batch is
        // padded to a length its rows actually need. Order is restored by
        // writing results back through the permutation.
        let mut order: Vec<usize> = (0..encodings.len()).collect();
        order.sort_by_key(|&i| encodings[i].get_ids().len());

        let mut out: Vec<Vec<f32>> = vec![Vec::new(); encodings.len()];
        let mut start = 0usize;
        let mut batch_max = 0usize;
        for cursor in 0..order.len() {
            let len = encodings[order[cursor]].get_ids().len().max(1);
            let candidate_max = batch_max.max(len);
            let rows = cursor - start + 1;
            let cost = rows.saturating_mul(candidate_max).saturating_mul(candidate_max);
            if cursor > start && cost > self.max_attention_units {
                let slice: Vec<tokenizers::Encoding> = order[start..cursor]
                    .iter()
                    .map(|&i| encodings[i].clone())
                    .collect();
                let vecs = self.infer(&slice)?;
                for (slot, v) in order[start..cursor].iter().zip(vecs) {
                    out[*slot] = v;
                }
                start = cursor;
                batch_max = len;
            } else {
                batch_max = candidate_max;
            }
        }
        if start < order.len() {
            let slice: Vec<tokenizers::Encoding> = order[start..]
                .iter()
                .map(|&i| encodings[i].clone())
                .collect();
            let vecs = self.infer(&slice)?;
            for (slot, v) in order[start..].iter().zip(vecs) {
                out[*slot] = v;
            }
        }
        anyhow::ensure!(
            out.iter().all(|v| v.len() == F2LLM_DIM),
            "internal: {} embedding(s) were never filled",
            out.iter().filter(|v| v.is_empty()).count()
        );
        Ok(out)
    }
}

