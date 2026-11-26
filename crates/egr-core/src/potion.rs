//! `potion-code-16m-v2`: the STATIC filter `quick` scores every chunk with.
//!
//! A model2vec-style table, not a transformer:
//! `Gather -> DequantizeLinear -> Mul(mask) -> ReduceSum -> Div -> ReduceL2 ->
//! Div`, 63,457 x 256 uint8, `(q - 126) * 0.04673713`, output 256-dim, mean over
//! REAL tokens and L2-normalised **inside the graph**.
//!
//! This module owns the MODEL (artifacts, tokenizer, the `Embedder` adapter).
//! The forward belongs to the runtime seam (`src/infer/`), exactly as for
//! `f2llm.rs`: `Pooling::GraphVector` tells a runtime to pass the graph's pooled
//! row through and not pool it a second time.
//!
//! Why it exists: the session used to be built inside the *client*
//! (`quick/potion.rs`), which put a model in the process constraint 1 says must
//! not own one — measured, that client peaked at 273 MB for a 1.4 MB tree while
//! the daemon's RSS did not move. The daemon serves it over `Request::Embed`
//! like any other model; `Role::Static` keeps it out of `pick`/`EGR_EMBEDDER`,
//! so it can never be the thing that writes `vectors.bin`.
//!
//! **Two artifact-level traps, both measured:**
//!   1. `with_truncation(None)` is MANDATORY. The shipped tokenizer config sets
//!      `truncation.max_length=512` and 82% of `quick`'s chunks exceed it; the
//!      graph accepts any sequence length, so the default silently hides ~28% of
//!      corpus tokens. `limits::table` has no entry for `Kind::Static`, and the
//!      assertion below is what keeps that true if somebody adds one.
//!   2. The tokenizer is WordPiece with an EMPTY special-token template, so a
//!      query and a document tokenize by the same rule and `add_special_tokens`
//!      adds nothing. A "static filter" needs that symmetry.
//!
//! Batching: [`POTION_BATCH_ROWS`] per forward. The graph's attention is linear
//! (no S² term), so `infer::embed_all`'s quadratic attention budget does not
//! describe it and `usize::MAX` is passed to keep a page in one forward — the
//! shape the pre-daemon client used.

use anyhow::{Context, Result};
use tokenizers::Tokenizer;

use crate::embedder::{Embedder, LoadTimings};
use crate::infer::{self, LoadRequest, RuntimeKind};
use crate::limits::{self, Truncated};

/// Rows per inference request. Fixed: batching differences are a benchmark
/// question here, and 64 measured ~880 chunks/s with no measurable RSS penalty
/// (64 x 256 f32 is 64 KB of buffers).
pub(crate) const POTION_BATCH_ROWS: usize = 64;
/// Fixed by the graph (`embeddings` output width).
pub(crate) const POTION_DIM: u32 = 256;
/// The float output tensor: already pooled and normalised (`GraphVector`).
const OUTPUT: &str = "embeddings";

/// The registry entry for the static filter — one lookup, so a rename stays a
/// registry edit and every caller follows.
///
/// `#[cfg(test)]`: production code reaches the entry through the registry's
/// `open` fn pointer, and an unused accessor is a build warning.
#[cfg(test)]
pub(crate) fn spec() -> &'static crate::models::registry::ModelSpec {
    crate::models::registry::by_cli_name("potion").expect("the registry always carries `potion`")
}

fn load_tokenizer(path: &std::path::Path) -> Result<Tokenizer> {
    let mut tokenizer = Tokenizer::from_file(path)
        .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", path.display()))?;
    // Trap 1: `None` IS "no truncation" (tokenizers 0.22 has no
    // `no_truncation()` builder).
    tokenizer
        .with_truncation(None)
        .map_err(|e| anyhow::anyhow!("clear truncation: {e}"))?;
    Ok(tokenizer)
}

/// The tokenizer, loaded exactly as [`PotionEmbedder`] loads it (no truncation).
///
/// `#[cfg(test)]`: the trap it exists for (a >512-token body must tokenize to
/// >512 ids) is only observable through the real tokenizer, and production code
/// must reach one through an opened embedder.
#[cfg(test)]
pub(crate) fn tokenizer_for_test() -> Result<Tokenizer> {
    load_tokenizer(&spec().tokenizer_path(&spec().dir()))
}

pub(crate) struct PotionEmbedder {
    model: Box<dyn infer::LoadedModel>,
    tokenizer: Tokenizer,
    model_id: String,
    dim: u32,
    truncated: Truncated,
}

impl PotionEmbedder {
    /// Load through the registry entry. `spec` is the ONE statement of this
    /// model's ceremony, pooling and weights, so a change there is not a change
    /// here; `kind` is the runtime and the artifact is the same file for both.
    pub(crate) fn open_in_timed(
        spec: &'static crate::models::registry::ModelSpec,
        kind: RuntimeKind,
    ) -> Result<(Self, LoadTimings)> {
        let mut timing = LoadTimings::default();
        let dir = spec.dir_or_refuse()?;
        let weights = spec.weights_for(&dir, kind).with_context(|| {
            format!(
                "`{}` ships no weights for runtime `{}`",
                spec.name,
                kind.as_str()
            )
        })?;
        let tok_path = spec.tokenizer_path(&dir);
        for f in [&weights, &tok_path] {
            anyhow::ensure!(
                f.is_file(),
                "potion artifact missing: {} — see models/potion/ (quick needs the staged \
                 static-filter model; `egr index` + `egr search` do not)",
                f.display()
            );
        }
        crate::artifacts::verify_listed(&dir, &["model_int8.onnx", "tok_onnx.json"])?;

        // No cap, and this assertion is what keeps it that way: the tokenizer
        // below is loaded without truncation on purpose.
        anyhow::ensure!(
            limits::resolve(spec.ceremony)?.is_none(),
            "`{}` must have no token cap — the graph has no positional ceiling and its \
             tokenizer ships max_length=512, which would silently cut 28% of tokens",
            spec.name
        );

        let t_tokenizer = std::time::Instant::now();
        let tokenizer = load_tokenizer(&tok_path)?;
        timing.tokenizer_load_ms = t_tokenizer.elapsed().as_millis() as u64;

        let t_model = std::time::Instant::now();
        let model = infer::runtime(kind)?
            .load(&LoadRequest {
                weights: &weights,
                model_name: spec.name,
                dim: POTION_DIM,
                pooling: spec.pooling,
                graph: spec.graph,
                output: OUTPUT,
            })
            .with_context(|| format!("load potion through the {} runtime", kind.as_str()))?;
        anyhow::ensure!(
            model.dim() == POTION_DIM,
            "{} runtime loaded a dim-{} model, expected {POTION_DIM}",
            kind.as_str(),
            model.dim()
        );
        timing.session_load_ms = t_model.elapsed().as_millis() as u64;

        let (model_id, dim) = (spec.identity)(spec)?;
        Ok((
            Self {
                model,
                tokenizer,
                model_id,
                dim,
                truncated: Truncated::default(),
            },
            timing,
        ))
    }
}

impl Embedder for PotionEmbedder {
    fn dim(&self) -> u32 {
        self.dim
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn truncated(&self) -> Truncated {
        // Inert by construction (no cap ⇒ no overflow evidence), and kept as a
        // field rather than a `Truncated::default()` literal so the day a cap
        // appears the count has somewhere to live.
        self.truncated
    }
    fn chunk_input(&self, path: &str, body: &str) -> String {
        crate::ceremony::document(crate::ceremony::Kind::Static, "", path, body)
    }
    fn query_input(&self, query: &str) -> String {
        crate::ceremony::query(crate::ceremony::Kind::Static, "", query)
    }
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        // Paging lives HERE as well as at the caller: a page of
        // `POTION_BATCH_ROWS` (what `quick` sends) is one forward either way, and
        // a caller that hands over a larger slice cannot turn one forward into a
        // 300 MB f32 padding buffer. `usize::MAX` inside `embed_all`: the
        // quadratic attention budget is f2llm's shape, not this graph's.
        let mut out = Vec::with_capacity(texts.len());
        for page in texts.chunks(POTION_BATCH_ROWS) {
            let (vectors, cut) = infer::embed_all(
                self.model.as_mut(),
                &self.tokenizer,
                page,
                usize::MAX,
                limits::DEFAULT_TOKEN_LIMIT,
            )?;
            limits::accumulate(&mut self.truncated, cut);
            out.extend(vectors);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
