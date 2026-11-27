//! Embedder trait + backends: deterministic stub (v1) and gemma-2 q8 via
//! ort (m2).
//!
//! The trait is the contract; the swap gate keys on model_id + dim. The
//! stub produces stable pseudo-random unit vectors from blake3 hashes —
//! plumbing-accurate (same dim, batching, normalization) so the storage and
//! search stack is fully testable without any model download.
//!
//! GemmaEmbedder (m2): EmbeddingGemma-2 q8 ONNX (onnx-community export),
//! in-process via ort with pyke's static ORT 1.31 (AVX2 minimum — SPEC §1.3).
//! Verified properties (probe, pre-commit):
//!   - multimodal graph runs text-only fed zero-length [0,512] tensors for
//!     image/video/audio inputs (they are MANDATORY graph inputs)
//!   - sentence_embedding output is graph-pooled + L2-normalized (norm
//!     exactly 1.0) — manual pooling is a non-goal (SPEC §5)
//!   - q8 vs fp32 ground truth: worst cosine 0.999911, ranking 7/7 identical
//!   - MRL: truncate 768→256 then RE-NORMALIZE (mandatory; measured 6/7
//!     top-1 retention on the probe corpus)
//!   - prefix ceremony: docs `title: <name> | text: <body>`, queries
//!     `task: code retrieval | query: <text>`

use anyhow::{Context, Result};

use crate::artifacts::verify_artifacts;
// The identity/integrity helpers moved to `artifacts.rs` (35 KB cap, pure
// split): re-exported so `crate::embedder::{model_id_for, cached_identity}`
// — used by f2llm.rs and remote/lifecycle.rs — keeps working unchanged.
pub(crate) use crate::artifacts::cached_identity;
pub use crate::artifacts::model_id_for;
use crate::limits::{self, Limits, Truncated};

/// v1 stub dim — kept as the fallback backend's dim.
pub const STUB_DIM: u32 = 256;

/// Split of one embedder load, integer milliseconds (SPEC §2.5).
/// Replaces the hand-probed "274 ms session + 220 ms tokenizer" that could not
/// be checked from the binary. `embedder_load - (session + tokenizer)` is
/// artifact identity/verification plus ort env setup, not a missing stage.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LoadTimings {
    pub session_load_ms: u64,
    pub tokenizer_load_ms: u64,
}

pub trait Embedder: Send + Sync {
    fn dim(&self) -> u32;
    fn model_id(&self) -> &str;
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    /// Input text for one indexed chunk. Backends apply their ceremony
    /// here (stub: raw body; gemma: `title: <file> | text: <body>`).
    /// Called by both streaming-rebuild passes so rebuilds are
    /// byte-identical.
    fn chunk_input(&self, path: &str, body: &str) -> String;
    /// Input text for a query. Default: raw query (stub); gemma applies
    /// `task: code retrieval | query: <text>`.
    fn query_input(&self, query: &str) -> String {
        query.to_string()
    }
    /// Cumulative token-cap losses since this embedder was built (§9.8),
    /// as ONE snapshot shape for the whole crate.
    ///
    /// Backends RECORD here and nothing else. The policy lives in
    /// [`limits::enforce`], which runs at callers that can attribute the
    /// loss (the index rebuild knows the chunk paths; `search` knows it sent
    /// the query); a daemon answers with the count on the wire instead,
    /// because its client owns the policy. The default is the zero value:
    /// the stub hashes text and cannot truncate, and a test double must not
    /// be forced to carry telemetry it does not have.
    fn truncated(&self) -> Truncated {
        Truncated::default()
    }
    /// Human model name for messages, from `model_id` by default — the id
    /// carries artifact hashes (`f2llm-80m-q8:<hash>:<hash>`) and is
    /// unreadable in a hint.
    fn model_name(&self) -> &'static str {
        limits::model_name_for(self.model_id())
    }
    /// True when a daemon answered this invocation (SPEC §7.0). Default
    /// false: an in-process embedder has no daemon to name in a remedy.
    fn via_daemon(&self) -> bool {
        false
    }
    /// Milliseconds spent on socket round trips, summed over the embed calls
    /// of this invocation. 0 in-process (SPEC §7.0). Exposed here so a caller
    /// that holds an `Embedder` (the cosine judge) can report the same
    /// `timings_ms.daemon` the backend enum does, without downcasting.
    fn daemon_ms(&self) -> u64 {
        0
    }
}

/// Deterministic stub: hash(text) → seed → unit vector.
/// NOT semantic — proximity in this space is meaningless; it exists to
/// exercise the pipeline and prove scan/score/merge correctness.
/// Fills ALL dims (REVIEW.md N9): rounds scale with dim so no dead dims.
pub struct StubEmbedder {
    pub dim: u32,
    model: String,
}

impl StubEmbedder {
    pub fn new(dim: u32) -> Self {
        Self {
            dim,
            model: format!("stub-{dim}"),
        }
    }
}

impl Embedder for StubEmbedder {
    fn dim(&self) -> u32 {
        self.dim
    }
    fn model_id(&self) -> &str {
        &self.model
    }
    fn chunk_input(&self, _path: &str, body: &str) -> String {
        body.to_string()
    }
    fn embed_batch(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        let d = self.dim as usize;
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            let mut v = vec![0f32; d];
            let mut off = 0usize;
            // one blake3 round per 32 values — rounds scale with dim so ALL
            // dims are filled (REVIEW.md N9)
            for round in 0u32.. {
                if off >= d {
                    break;
                }
                let h = blake3::hash(&[t.as_bytes(), &round.to_le_bytes()].concat());
                for b in h.as_bytes() {
                    if off >= d {
                        break;
                    }
                    v[off] = (*b as f32 - 127.5) / 127.5;
                    off += 1;
                }
            }
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x /= norm;
                }
            }
            out.push(v);
        }
        Ok(out)
    }
}

// ============================================================================
// m2: gemma-2 q8 backend
// ============================================================================

/// MRL slice: keep the first `dim` of a `GEMMA_FULL_DIM`-wide vector and
/// re-normalize. ONE definition, called by the ort session (`GemmaEmbedder::
/// infer`) and by the burn port's gemma arm, so the two runtimes cannot drift on
/// the operation that defines gemma's output width.
///
/// Re-normalizing is mandatory, not cosmetic: truncation shrinks the norm, and
/// the index scores on unit vectors (measured 6/7 top-1 retention through the
/// slice on the probe corpus).
pub fn mrl_truncate(v: &[f32], dim: usize) -> Result<Vec<f32>> {
    anyhow::ensure!(
        v.len() >= dim && dim > 0,
        "MRL slice wants {dim} of {} components",
        v.len()
    );
    let mut out = v[..dim].to_vec();
    let norm: f32 = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    anyhow::ensure!(
        norm > 0.0 && norm.is_finite(),
        "MRL slice produced a degenerate {dim}-dim vector (norm {norm}) — refusing to write it \
         into the index (SPEC §2.5)"
    );
    for x in &mut out {
        *x /= norm;
    }
    Ok(out)
}

/// Output = first 256 of 768 dims (MRL), re-normalized after truncation.
const GEMMA_MRL_DIM: usize = 256;
const GEMMA_FULL_DIM: usize = 768;

/// Model directory for the gemma entry, read through the registry (one
/// definition of the path, shared with `remote`/`status`).
pub fn model_dir() -> std::path::PathBuf {
    crate::models::registry::by_cli_name("gemma")
        .expect("the registry carries gemma")
        .dir()
}

/// Gemma's MRL width: a config value (SPEC §5) with `EGR_MRL_DIM` as the
/// pre-config-file override used by probe-harness ablations.
///
/// ONE reader for both gemma runtimes. Only trained sizes are accepted — an
/// arbitrary prefix is not a supported Matryoshka point, and `EGR_MRL_DIM=300`
/// silently answered with 300 dims would produce vectors no query was trained
/// to match.
pub fn gemma_mrl_dim() -> Result<usize> {
    match std::env::var("EGR_MRL_DIM") {
        Ok(v) => {
            let d: usize = v.parse().with_context(|| format!("EGR_MRL_DIM={v:?}"))?;
            anyhow::ensure!(
                matches!(d, 128 | 256 | 512 | 768),
                "EGR_MRL_DIM must be one of 128/256/512/768, got {d}"
            );
            Ok(d)
        }
        Err(_) => Ok(GEMMA_MRL_DIM),
    }
}

pub struct GemmaEmbedder {
    /// Kept alive for the Session's lifetime: dropping the Environment
    /// while a Session exists is UB in ORT. Read never happens by design.
    #[allow(dead_code)]
    env: ort::environment::Environment,
    session: ort::session::Session,
    tokenizer: tokenizers::Tokenizer,
    /// model_id includes the onnx_data sha256 prefix (W4): two different
    /// downloads of "the same" model can never mix vectors in one index.
    model_id: String,
    dim: u32,
    /// Matryoshka truncation length actually used (128/256/512/768).
    mrl_dim: usize,
    /// Task instruction for queries (embeddinggemma prompt set).
    query_task: String,
    /// Include the parent directory in the document title.
    doc_title_parent: bool,
    /// Attention-unit budget (AFT local_embed.rs): batch × max_len² caps
    /// transient attention memory. 4M units ≈ ≤2.5GB peak at 512 tokens;
    /// our default 2048-token cap would allow (2048² × 1 = 4.19M) per single
    /// row, so batches of long chunks split to single rows automatically.
    max_attention_units: usize,
    /// Token cap + model ceiling, resolved from [`crate::limits`] — the ONE
    /// translation between a char budget and a token budget. No token
    /// constant lives in this file.
    limits: Limits,
    /// Cumulative texts the cap cut (§9.8). Summed, not per-batch: a whole
    /// index is one number to report.
    truncated: Truncated,
}

/// EGR_ATTENTION_UNITS override for the probe harness; default 1_000_000.
fn env_attention_units() -> usize {
    std::env::var("EGR_ATTENTION_UNITS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1_000_000)
}

impl GemmaEmbedder {
    /// Load the default artifact directory. See [`Self::open_in_timed`].
    pub fn open_timed() -> Result<(Self, LoadTimings)> {
        Self::open_in_timed(&model_dir())
    }

    /// Load artifacts, returning the session/tokenizer split of the load
    /// cost. That split is telemetry (§2.5) and stays out of the `Embedder`
    /// trait: it would make query-time state depend on construction history.
    pub fn open_in_timed(dir: &std::path::Path) -> Result<(Self, LoadTimings)> {
        let mut timing = LoadTimings::default();
        use tokenizers::Tokenizer;

        // Attention is O(L²) per row; the budget caps RSS from the fp32
        // score buffers ORT keeps per batch. 1M units ≈ ≤2 long chunks per
        // batch → peak RSS ~0.9–1 GB instead of 2.2 GB (measured), for a few
        // percent of throughput. AFT's 4M default assumes ~400-token chunks.
        let max_attention_units = env_attention_units();

        let onnx = dir.join("model_quantized.onnx");
        let onnx_data = dir.join("model_quantized.onnx_data");
        let tok_path = dir.join("tokenizer.json");
        for f in [&onnx, &onnx_data, &tok_path] {
            anyhow::ensure!(f.is_file(), "model artifact missing: {}", f.display());
        }

        // W3/X1: verify integrity + derive identity in one pass. X2: the
        // fp32 reference pair is optional and never a startup dependency.
        let hashes = verify_artifacts(dir)?;
        // W4/X6: model_id keys on the weights blob AND the tokenizer —
        // same weights with a different tokenizer produce different
        // vectors, so both must be pinned for the swap gate to hold.
        // The suffix is a blake3 prefix, not sha256 (X3).
        let model_id = format!("gemma-2-q8:{}:{}", hashes.weights, hashes.tokenizer);

        // AFT-proven session policy: Level3, half-core intra threads capped
        // at 8, arena shrinkage off for query-sized runs (CLI process: each
        // run exits; RSS lifetime is seconds).
        let t_session = std::time::Instant::now();
        let env = crate::ortenv::shared().clone();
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
        let mut sb = ort::session::Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("session builder: {e}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("opt level: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("intra threads: {e}"))?;
        let session = sb
            .commit_from_file(&onnx)
            .map_err(|e| anyhow::anyhow!("load {}: {e}", onnx.display()))?;
        timing.session_load_ms = t_session.elapsed().as_millis() as u64;

        let t_tokenizer = std::time::Instant::now();
        // The token cap comes from `limits` (flag/env/TOML already resolved
        // by `Config::apply`) — this file must not hardcode one. `resolve`
        // refuses a value the model cannot attend to, with the arithmetic,
        // instead of silently clamping it.
        let lim = limits::resolve(crate::ceremony::Kind::Gemma)?
            .context("gemma must have a token-limit policy")?;
        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", tok_path.display()))?;
        // gemma config ships an unbounded model_max_length; force real
        // truncation so no inference can exceed the configured cap.
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: lim.token_limit,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("set truncation: {e}"))?;
        timing.tokenizer_load_ms = t_tokenizer.elapsed().as_millis() as u64;

        let mrl_dim = gemma_mrl_dim()?;

        Ok((
            Self {
                env,
                session,
                tokenizer,
                model_id,
                dim: mrl_dim as u32,
                mrl_dim,
                // Ceremony knobs: config values in the TOML tier; env overrides
                // are the probe-harness ablation surface.
                query_task: std::env::var("EGR_QUERY_TASK")
                    .unwrap_or_else(|_| "code retrieval".to_string()),
                doc_title_parent: matches!(std::env::var("EGR_DOC_TITLE").as_deref(), Ok("parent")),
                max_attention_units,
                limits: lim,
                truncated: Truncated::default(),
            },
            timing,
        ))
    }

    /// One inference over one tokenized batch. Pads to the batch-longest,
    /// feeds empty multimodal tensors, extracts sentence_embedding [B, 768],
    /// MRL-truncates to 256 and re-normalizes. Returns the vectors plus the
    /// slice-local truncation evidence (`embed_batch` remaps it into
    /// caller-batch rows before accumulating — the `Truncated` contract).
    fn infer(&mut self, encodings: &[tokenizers::Encoding]) -> Result<(Vec<Vec<f32>>, Truncated)> {
        use ort::value::Tensor;

        let batch = encodings.len();
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(1)
            .max(1);

        // §9.8: an EXACT overflow count, not a length heuristic. The
        // tokenizer keeps the cut remainder in `overflowing`, so a text that
        // fits exactly is never flagged and a cut one always is; the old
        // `ids.len() >= GEMMA_MAX_TOKENS` check could not tell those apart.
        // RECORD ONLY: `limits::enforce` at the caller (or the daemon's wire
        // field) turns this into a refusal or a reported number.
        //
        // The evidence is SLICE-LOCAL here (row 0 = first row of this
        // slice); `embed_batch` folds it through `Truncated::remap` with the
        // identity offset before accumulating (the `Truncated` contract).
        let evidence = limits::count_truncations(
            self.limits.token_limit,
            encodings.iter().map(limits::row_evidence),
        );

        let mut ids = vec![0i64; batch * max_len];
        let mut mask = vec![0i64; batch * max_len];
        for (row, enc) in encodings.iter().enumerate() {
            let row_ids = enc.get_ids();
            let row_mask = enc.get_attention_mask();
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
        let empty = || ndarray::Array2::<f32>::from_shape_vec((0, 512), vec![]).unwrap();

        let inputs = ort::inputs![
            "input_ids" => Tensor::from_array(ids_arr).context("ids tensor")?,
            "attention_mask" => Tensor::from_array(mask_arr.clone()).context("mask tensor")?,
            "image_features" => Tensor::from_array(empty()).context("img tensor")?,
            "video_features" => Tensor::from_array(empty()).context("vid tensor")?,
            "audio_features" => Tensor::from_array(empty()).context("aud tensor")?,
        ];

        let outputs = self.session.run(inputs).context("gemma inference")?;
        let emb = outputs["sentence_embedding"]
            .try_extract_tensor::<f32>()
            .context("extract sentence_embedding")?;
        let shape = emb.0.to_vec();
        let data = emb.1;
        anyhow::ensure!(
            shape.len() == 2 && shape[1] as usize == GEMMA_FULL_DIM,
            "unexpected output shape {shape:?}"
        );

        // MRL truncate + re-normalize. Output rows are graph-pooled and
        // unit-norm; truncation shrinks the norm, renorm restores it. The burn
        // gemma arm calls the SAME helper after its own pooling.
        let mut out = Vec::with_capacity(batch);
        for row in 0..batch {
            let base = row * GEMMA_FULL_DIM;
            out.push(mrl_truncate(
                &data[base..base + GEMMA_FULL_DIM],
                self.mrl_dim,
            )?);
        }
        Ok((out, evidence))
    }
}

impl Embedder for GemmaEmbedder {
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
        let p = std::path::Path::new(path);
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or(path);
        // The card's document prompt is `title: {title or filename} | text:`.
        // A bare basename throws away directory context (pops/k8s.yaml` vs
        // `data/alerts.yaml`); `parent` keeps the last two components.
        let title = if self.doc_title_parent {
            match (
                p.parent()
                    .and_then(|d| d.file_name())
                    .and_then(|s| s.to_str()),
                p.file_name().and_then(|s| s.to_str()),
            ) {
                (Some(dir), Some(file)) => format!("{dir}/{file}"),
                _ => name.to_string(),
            }
        } else {
            name.to_string()
        };
        format!("title: {title} | text: {body}")
    }
    fn query_input(&self, query: &str) -> String {
        format!("task: {} | query: {query}", self.query_task)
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

        // AFT's attention-unit budget, adapted: split order-preserving so a
        // batch of long chunks can't balloon peak RSS. cost = rows × max².
        // Each `infer` slice reports SLICE-LOCAL truncation evidence; the
        // identity offset `rows[r] = start + r` remaps it into the caller's
        // rows and `texts.len()` makes `slots` the batch the CALLER passed
        // (the `Truncated` contract — without the offset a later slice
        // names the wrong text in a refusal).
        let mut result = Vec::with_capacity(encodings.len());
        let mut start = 0usize;
        let mut batch_max = 0usize;
        for (i, enc) in encodings.iter().enumerate() {
            let len = enc.get_ids().len().max(1);
            let candidate_max = batch_max.max(len);
            let cost = (i - start + 1)
                .saturating_mul(candidate_max)
                .saturating_mul(candidate_max);
            if i > start && cost > self.max_attention_units {
                let (vecs, evidence) = self.infer(&encodings[start..i])?;
                let rows: Vec<usize> = (start..i).collect();
                limits::accumulate(
                    &mut self.truncated,
                    Truncated::remap(evidence, &rows, texts.len()),
                );
                result.extend(vecs);
                start = i;
                batch_max = len;
            } else {
                batch_max = candidate_max;
            }
        }
        {
            let (vecs, evidence) = self.infer(&encodings[start..])?;
            let rows: Vec<usize> = (start..encodings.len()).collect();
            limits::accumulate(
                &mut self.truncated,
                Truncated::remap(evidence, &rows, texts.len()),
            );
            result.extend(vecs);
        }
        Ok(result)
    }
}

// ----------------------------------------------------------------------------
// build_embedder + artifact verification helpers
// ----------------------------------------------------------------------------

/// Print a status line unless quiet was requested. `EGR_QUIET=1` mirrors the
/// flag for callers that cannot pass argv (MCP, scripts); there is exactly one
/// place that decides what "quiet" means.
pub fn status_line(msg: &str) {
    if std::env::var_os("EGR_QUIET").is_some() || std::env::var_os("EGR_MCP_QUIET").is_some() {
        return;
    }
    eprintln!("{msg}");
}

/// The single constructor every command uses (R7: no inline backend
/// construction at call sites).
///
/// Resolution is a REGISTRY walk, not a dispatch chain (`models/registry.rs`):
///   1. `EGR_EMBEDDER` set → that registry entry (unknown name is a loud error
///      listing the valid names);
///   2. unset → first auto-detectable entry whose artifacts exist, registry
///      order (f2llm, then gemma), else the stub.
///
/// The RUNTIME is orthogonal: `EGR_INFER_RUNTIME` (from `--infer-runtime`) picks
/// the engine for whichever model is chosen. The pair is validated before any
/// load — an unsupported combination names both sides and the supported set.
/// Because `model_id` never includes the runtime, switching engines on an
/// existing index does not trip `Store::init`'s swap gate.
///
/// Every branch prints the choice (§2.5: no silent backend selection), and the
/// line always carries the runtime so a burn run can never be mistaken for ort.
/// The spec this process would embed with, resolved WITHOUT loading it.
///
/// Same order as [`build_embedder`] — `EGR_EMBEDDER` when set, else the
/// registry's auto-detected pick — because a caller asking "what would this
/// daemon embed with" must not get a different answer from the one a request
/// will get. Exists for `serve`'s warm decision: a STUB daemon has no judge to
/// warm, and `registry::pick` alone does not see `EGR_EMBEDDER` (measured: the
/// fleet tests' stub daemons pre-loaded 195 MB of hs1 before this existed).
pub(crate) fn resolved_spec(
    runtime: crate::infer::RuntimeKind,
) -> Result<&'static crate::models::ModelSpec> {
    match std::env::var("EGR_EMBEDDER").as_deref() {
        Ok(name) => crate::models::registry::by_cli_name(name).ok_or_else(|| {
            anyhow::anyhow!(
                "EGR_EMBEDDER must be one of: {} (got '{name}')",
                crate::models::registry::cli_names()
            )
        }),
        Err(_) => Ok(crate::models::registry::pick(runtime)),
    }
}

pub fn build_embedder() -> Result<(Box<dyn Embedder>, LoadTimings)> {
    build_embedder_with(crate::infer::RuntimeKind::resolved()?)
}

/// [`build_embedder`] on a runtime the caller already resolved.
///
/// The command layer resolves first (`commands::runtime`): an existing index's
/// recorded runtime is the authority, and it is not always what
/// `EGR_INFER_RUNTIME` says. Re-reading the environment here would undo that
/// decision one frame down — the bug class this parameter exists to close.
pub fn build_embedder_with(
    runtime: crate::infer::RuntimeKind,
) -> Result<(Box<dyn Embedder>, LoadTimings)> {
    use crate::infer::{RuntimeKind, open_model};
    use crate::models::{ModelSpec, registry};

    // Validate the runtime's availability BEFORE the model choice, so
    // `--infer-runtime burn` on a build without the GPU backend fails with the
    // backend message rather than a model-not-found one.
    let runtime_name = runtime.as_str();
    if runtime == RuntimeKind::Burn && !crate::provider::supports(RuntimeKind::Burn) {
        // Force the one-message path in `infer::runtime`.
        crate::infer::runtime(runtime)?;
        unreachable!("runtime() must refuse burn on a build without the feature");
    }

    let explicit: Option<&'static ModelSpec> = match std::env::var("EGR_EMBEDDER").as_deref() {
        Ok(name) => Some(registry::by_cli_name(name).ok_or_else(|| {
            anyhow::anyhow!(
                "EGR_EMBEDDER must be one of: {} (got '{name}')",
                registry::cli_names()
            )
        })?),
        Err(_) => None,
    };

    match explicit {
        Some(spec) => {
            status_line(&format!(
                "embedder: {} ({}) [runtime {}]",
                spec.name,
                spec.dir().display(),
                runtime_name
            ));
            open_model(spec, runtime)
        }
        None => {
            let spec = registry::pick(runtime);
            if spec.cli_name == "stub" {
                // Name the dirs that were searched — "no artifacts" without
                // paths is unactionable.
                let tried: Vec<String> = registry::MODELS
                    .iter()
                    .filter(|s| s.auto_detect)
                    .map(|s| s.dir().display().to_string())
                    .collect();
                status_line(&format!(
                    "embedder: stub (no artifacts at {}) [runtime {}]",
                    tried.join(" , "),
                    runtime_name
                ));
            } else {
                status_line(&format!(
                    "embedder: {} (auto: {}) [runtime {}]",
                    spec.name,
                    spec.dir().display(),
                    runtime_name
                ));
            }
            open_model(spec, runtime)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_all_dims_at_runtime_dim() {
        let dim = STUB_DIM;
        let mut e = StubEmbedder::new(dim);
        let v = e.embed_batch(&["hello".into()]).unwrap().remove(0);
        assert_eq!(v.len(), dim as usize);
        for (i, x) in v.iter().enumerate() {
            assert!(x.abs() > 1e-6, "dim {i} dead — stub under-fills");
        }
        let n: f32 = v.iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-4);
        // deterministic
        let v2 = e.embed_batch(&["hello".into()]).unwrap().remove(0);
        assert_eq!(v, v2);
    }

    #[test]
    fn stub_chunk_input_is_raw_body() {
        let e = StubEmbedder::new(8);
        assert_eq!(
            e.chunk_input("/some/path.rs", "fn main() {}"),
            "fn main() {}"
        );
        assert_eq!(e.query_input("hello"), "hello");
    }

    /// m2: full backend path — artifact verification, session load,
    /// ceremony, MRL+renorm. Gated behind the real 313MB download.
    #[test]
    #[ignore = "requires gemma-2 q8 artifacts in models/embeddinggemma-2"]
    fn gemma_backend_end_to_end() {
        let mut e = super::GemmaEmbedder::open_timed().expect("open gemma").0;
        assert_eq!(e.dim(), 256);
        assert!(e.model_id().starts_with("gemma-2-q8:"));
        // X6: two hash components — weights and tokenizer
        assert_eq!(
            e.model_id().matches(':').count(),
            2,
            "model_id must pin weights:tokenizer"
        );

        let decorated: Vec<String> = vec![
            e.chunk_input(
                "/x/auth.rs",
                "pub async fn exchange_code(code: &str) -> Result<ApiKey> {",
            ),
            e.chunk_input("/x/groceries.txt", "eggs milk chocolate"),
        ];
        let vecs = e.embed_batch(&decorated).expect("embed");
        assert_eq!(vecs.len(), 2);
        for v in &vecs {
            assert_eq!(v.len(), 256);
            let n: f32 = v.iter().map(|x| x * x).sum();
            assert!((n - 1.0).abs() < 1e-4, "renorm failed: {n}");
        }
        assert_eq!(
            e.query_input("find auth"),
            "task: code retrieval | query: find auth"
        );
    }
}
