//! F2LLM-v2-80M: Qwen3-architecture embedder. This module is now the CEREMONY
//! and IDENTITY half plus a thin `Embedder` adapter; the forward lives in the
//! runtime seam (`src/infer/`), so this file no longer knows which engine ran
//! it.
//!
//! Artifact: ORT path is the locally built int8 ONNX (`optimum-cli export onnx
//! --task feature-extraction`, then dynamic-int8 quantized per-channel on
//! MatMul + Gather, 77 MB) with two safety edits applied and verified at build
//! time:
//!
//!   1. **NaN-guard removal** — the HF export carries `IsNaN → Where` after
//!      every softmax (a full-grid `[B,H,S,S]` select costing ~66 ms/batch and
//!      inflating peak RSS ~290 MB). It only fires on a fully-masked attention
//!      row, which cannot occur in causal attention (row 0 always attends to
//!      itself). Verified bit-identical to 1.2e-07.
//!   2. **`-inf` → `-1e4` sentinel** — keeps the degenerate-row case finite at
//!      zero node cost. Measured 5.96e-08 vs the unedited export, and it is
//!      *faster* than `-inf` (1935 vs 1903 tok/s) because ORT avoids its
//!      inf-handling paths.
//!
//! BURN path (the `egr-gpu` backend, `--infer-runtime burn`) reads the official fp32
//! safetensors instead; the two artifacts are two encodings of the same model,
//! which is why `model_id` hashes the ONNX blob under BOTH runtimes (see
//! `models/registry.rs`): a runtime must not invalidate an index.
//!
//! Properties the code must honour (SPEC §5.3), now stated once in the registry
//! and enforced in `infer/mod.rs`:
//!   - **last-token pooling** (`1_Pooling/config.json`: `pooling_mode_lasttoken:
//!     true`). The pooled row is `[row, len-1]` — NEVER `[row, S-1]`, a padding
//!     position in a batched call that yields finite-but-wrong vectors with no
//!     error (REVIEW-r8's top bucketing risk).
//!   - three graph inputs on ort (`input_ids`, `attention_mask`, `position_ids`).
//!   - 320-dim output, no MRL truncation (the model is already this small).
//!   - **the token cap is NOT a constant here.** `crate::limits` resolves it
//!     (default 2048, `--max-tokens`/`EGR_MAX_TOKENS` override, ceiling =
//!     `max_position_embeddings: 40960`) and the tokenizer is built with it. A
//!     text the cap cuts is recorded as EXACT overflow evidence and refused at
//!     the caller unless `--allow-truncation`.
//!
//! Batching: length-sorted buckets, because attention is O(S²) per row and a
//! batch padded to the longest chunk bills every row at that length. That logic
//! moved into `infer::embed_all` (one definition for both runtimes); it measured
//! 852 → 1521 tok/s on the probe corpus.

use anyhow::{Context, Result};
use tokenizers::Tokenizer;

use crate::embedder::{Embedder, LoadTimings};
use crate::infer::{self, LoadRequest, RuntimeKind};
use crate::limits::{self, Limits, Truncated};

/// Model output width — fixed by the architecture, not a config value.
/// `pub(crate)` because a daemon client needs the width to name the socket and
/// validate responses without loading the model (`models::registry`).
pub(crate) const F2LLM_DIM: usize = 320;

/// The float output tensor both runtimes must produce.
const OUTPUT: &str = "last_hidden_state";

pub struct F2llmEmbedder {
    model: Box<dyn infer::LoadedModel>,
    tokenizer: Tokenizer,
    model_id: String,
    dim: u32,
    /// Attention-unit budget: batch_rows × max_len² caps transient attention
    /// memory. 1M units ≈ ≤0.7 GB peak (measured).
    max_attention_units: usize,
    /// Query instruction prefix (F2LLM card: `Instruct: <task>\nQuery: <q>`).
    query_task: String,
    /// Document ceremony: "" = raw (card default), "file" = basename prefix,
    /// "parent" = last two path components.
    ///
    /// Default is `file`, not raw — measured, not assumed. The card says
    /// documents should be encoded raw; on our corpus the filename prefix wins
    /// end-to-end through egr: 22/26 vs 19/26 semantic recall@10 (44 chunks, 26
    /// semantic queries). Code filenames carry real signal (`retry.rs`,
    /// `k8s.yaml`) that a 320-dim code-specialist model uses. Raw remains
    /// reachable via `EGR_DOC_TITLE=""` for A/B runs.
    doc_title: String,
    /// This model's ceremony kind, from the registry entry that built it.
    ceremony: crate::ceremony::Kind,
    /// Token cap + the model ceiling it was checked against, resolved from
    /// [`crate::limits`] — the single source of truth. No token constant lives
    /// here; `limits::resolve` refuses a value the model cannot attend to
    /// instead of silently clamping it.
    limits: Limits,
    /// Texts the token cap cut, summed over this embedder's life (§9.8). The
    /// backends only RECORD here; the policy (`error unless
    /// --allow-truncation`) lives in `limits::enforce` at the caller.
    truncated: Truncated,
}

fn env_attention_units() -> usize {
    std::env::var("EGR_ATTENTION_UNITS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1_000_000)
}

impl F2llmEmbedder {
    /// Load the artifacts through `runtime`, returning the embedder and the
    /// weight/tokenizer split of the load cost. The split is telemetry (§2.5)
    /// and deliberately outside the `Embedder` trait: it would make query-time
    /// state depend on construction history.
    pub fn open_in_timed(
        spec: &'static crate::models::registry::ModelSpec,
        runtime: RuntimeKind,
    ) -> Result<(Self, LoadTimings)> {
        let mut timing = LoadTimings::default();
        let dir = spec.dir();
        let dir = dir.as_path();
        let tok_path = spec.tokenizer_path(dir);
        // The ONNX blob is required under EVERY runtime: it is the identity
        // anchor (see the module doc). A burn-only install that dropped it
        // would change `model_id` and silently invalidate the index.
        let onnx = dir.join("model_int8.onnx");
        let weights = dir.join(match runtime {
            RuntimeKind::Ort => "model_int8.onnx",
            RuntimeKind::Burn => "model.safetensors",
        });
        for f in [&onnx, &weights, &tok_path] {
            anyhow::ensure!(
                f.is_file(),
                "F2LLM artifact missing: {} — see models/f2llm80/README",
                f.display()
            );
        }

        // Identity keys on the ONNX blob + tokenizer under both runtimes.
        let model_id = crate::embedder::model_id_for(dir, &onnx)?;

        // The token cap comes from `limits` (flag/env/TOML already resolved by
        // `Config::apply`). `resolve` refuses a value the model cannot attend
        // to, with the arithmetic.
        let lim =
            limits::resolve(spec.ceremony)?.context("f2llm must have a token-limit policy")?;

        let t_tokenizer = std::time::Instant::now();
        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", tok_path.display()))?;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: lim.token_limit,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("set truncation: {e}"))?;
        timing.tokenizer_load_ms = t_tokenizer.elapsed().as_millis() as u64;

        // Model load AFTER the tokenizer so its time can be attributed to the
        // runtime alone.
        let t_model = std::time::Instant::now();
        let rt = infer::runtime(runtime)?;
        let model = rt
            .load(&LoadRequest {
                weights: &weights,
                model_name: "f2llm-80m",
                dim: F2LLM_DIM as u32,
                pooling: spec.pooling,
                graph: spec.graph,
                output: OUTPUT,
            })
            .with_context(|| format!("load f2llm through the {} runtime", runtime.as_str()))?;
        anyhow::ensure!(
            model.dim() == F2LLM_DIM as u32,
            "{} runtime loaded a dim-{} model, expected {F2LLM_DIM}",
            runtime.as_str(),
            model.dim()
        );
        timing.session_load_ms = t_model.elapsed().as_millis() as u64;

        Ok((
            Self {
                model,
                tokenizer,
                model_id,
                dim: F2LLM_DIM as u32,
                max_attention_units: env_attention_units(),
                query_task: std::env::var("EGR_QUERY_TASK")
                    .unwrap_or_else(|_| "code retrieval".to_string()),
                doc_title: std::env::var("EGR_DOC_TITLE").unwrap_or_else(|_| "file".to_string()),
                ceremony: spec.ceremony,
                limits: lim,
                truncated: Truncated::default(),
            },
            timing,
        ))
    }
}

impl Embedder for F2llmEmbedder {
    fn dim(&self) -> u32 {
        self.dim
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn truncated(&self) -> Truncated {
        self.truncated
    }
    fn model_name(&self) -> &'static str {
        self.limits.name
    }
    fn chunk_input(&self, path: &str, body: &str) -> String {
        // The ceremony has ONE definition (ceremony.rs) and the KIND comes from
        // the registry entry, so a ceremony change is a registry edit and never
        // a backend edit.
        crate::ceremony::document(self.ceremony, &self.doc_title, path, body)
    }
    fn query_input(&self, query: &str) -> String {
        crate::ceremony::query(self.ceremony, &self.query_task, query)
    }
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let (vectors, cut) = infer::embed_all(
            self.model.as_mut(),
            &self.tokenizer,
            texts,
            self.max_attention_units,
            self.limits.token_limit,
        )?;
        limits::accumulate(&mut self.truncated, cut);
        Ok(vectors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The runtime must NOT be part of `model_id`: extending an index across
    /// runtimes is the whole point of the seam, and a runtime in the hash would
    /// trip `Store::init`'s swap gate on the first burn run after an ort index
    /// — forcing a full re-embed for vectors that are the same weights.
    ///
    /// This is the test the brief demands ("verify with a test"). It compares
    /// the identity the two runtimes derive for the SAME artifact directory,
    /// without loading either model.
    #[test]
    fn model_id_is_identical_across_runtimes() {
        let _env = crate::testlock::env();
        let spec = crate::models::registry::by_cli_name("f2llm").expect("f2llm");
        let dir = spec.dir();
        if !dir.join("model_int8.onnx").is_file() {
            eprintln!("skipping: no f2llm artifacts at {}", dir.display());
            return;
        }
        // Both runtimes derive identity from the ONNX blob + tokenizer; the
        // function takes no runtime argument on purpose, and this pins that.
        let (id, dim) = (spec.identity)(spec).expect("identity");
        let via_ort = crate::embedder::model_id_for(&dir, &dir.join("model_int8.onnx"))
            .expect("ort-side identity");
        assert_eq!(id, via_ort, "f2llm identity must not depend on the runtime");
        assert_eq!(dim, F2LLM_DIM as u32);

        // And the burn weight file is NOT part of the hash: adding it to the
        // directory must not change the id (it does not, because nothing reads
        // it), which is what keeps an ort-built index valid under burn.
        assert!(
            id.starts_with("f2llm-80m-q8:"),
            "identity shape changed: {id}"
        );
        assert!(
            !id.contains("burn") && !id.contains("ort"),
            "a runtime leaked into model_id: {id}"
        );
    }

    /// Ceremony comes from the registry entry, so it cannot drift between a
    /// registry edit and a backend edit.
    #[test]
    fn ceremony_uses_the_registry_kind() {
        let _env = crate::testlock::env();
        let spec = crate::models::registry::by_cli_name("f2llm").expect("f2llm");
        assert_eq!(spec.ceremony, crate::ceremony::Kind::F2llm);
        assert_eq!(
            crate::ceremony::query(spec.ceremony, "code retrieval", "q"),
            "Instruct: code retrieval\nQuery: q",
            "the registry's Kind must select the f2llm template"
        );
    }
}
