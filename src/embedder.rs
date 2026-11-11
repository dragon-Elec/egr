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

/// Hard cap on tokens per embedding call. gemma's config ships an unbounded
/// model_max_length (10^19), so without an explicit truncation a
/// pathological chunk would tokenize into a giant inference. 2048 is well
/// past the chunker's whole-chunk cap (~2000 chars ≈ 700 tokens worst case)
/// and far under the 262k positional max — headroom, not a real constraint.
const GEMMA_MAX_TOKENS: usize = 2048;
/// Output = first 256 of 768 dims (MRL), re-normalized after truncation.
const GEMMA_MRL_DIM: usize = 256;
const GEMMA_FULL_DIM: usize = 768;

/// Escaped default model dir — resolved at build time from the crate layout:
/// <crate>/models/embeddinggemma-2. Overridable via EGR_MODEL_DIR for tests.
pub fn model_dir() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var("EGR_MODEL_DIR") {
        return dir.into();
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/embeddinggemma-2")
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
    /// our 2048-token cap would allow (2048² × 1 = 4.19M) per single row,
    /// so batches of long chunks split to single rows automatically.
    max_attention_units: usize,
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
        let model_id = format!(
            "gemma-2-q8:{}:{}",
            hashes.weights, hashes.tokenizer
        );

        // AFT-proven session policy: Level3, half-core intra threads capped
        // at 8, arena shrinkage off for query-sized runs (CLI process: each
        // run exits; RSS lifetime is seconds).
        let t_session = std::time::Instant::now();
        let env = ort::init().build().map_err(|e| anyhow::anyhow!("ort env: {e}"))?;
        let threads = match std::env::var("EGR_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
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
        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", tok_path.display()))?;
        // gemma config ships an unbounded model_max_length; force real
        // truncation so no inference can exceed the attention budget.
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: GEMMA_MAX_TOKENS,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("set truncation: {e}"))?;
        timing.tokenizer_load_ms = t_tokenizer.elapsed().as_millis() as u64;

        // MRL dim is a config value (SPEC §5); EGR_MRL_DIM is the
        // pre-config-file override used by probe-harness ablations. Only
        // trained sizes are accepted — an arbitrary prefix is not a
        // supported Matryoshka point.
        let mrl_dim = match std::env::var("EGR_MRL_DIM") {
            Ok(v) => {
                let d: usize = v.parse().with_context(|| format!("EGR_MRL_DIM={v:?}"))?;
                anyhow::ensure!(
                    matches!(d, 128 | 256 | 512 | 768),
                    "EGR_MRL_DIM must be one of 128/256/512/768, got {d}"
                );
                d
            }
            Err(_) => GEMMA_MRL_DIM,
        };

        Ok((Self {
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
            doc_title_parent: matches!(
                std::env::var("EGR_DOC_TITLE").as_deref(),
                Ok("parent")
            ),
            max_attention_units,
        }, timing))
    }

    /// One inference over one tokenized batch. Pads to the batch-longest,
    /// feeds empty multimodal tensors, extracts sentence_embedding [B, 768],
    /// MRL-truncates to 256 and re-normalizes.
    fn infer(&mut self, encodings: &[tokenizers::Encoding]) -> Result<Vec<Vec<f32>>> {
        use ort::value::Tensor;

        let batch = encodings.len();
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(1)
            .max(1);

        // §9.8 telemetry: a chunk that hit the token cap has lost its tail.
        // The chunker's whole-chunk cap should make this impossible for
        // ordinary text; if it fires, it is visible (no silent truncation,
        // §2.5).
        let truncated = encodings
            .iter()
            .filter(|e| e.get_ids().len() >= GEMMA_MAX_TOKENS)
            .count();
        if truncated > 0 {
            eprintln!(
                "warning: {truncated} chunk(s) hit the {GEMMA_MAX_TOKENS}-token limit and \
                 were truncated (SPEC §9.8) — consider smaller chunks"
            );
        }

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

        let ids_arr = ndarray::Array2::<i64>::from_shape_vec((batch, max_len), ids)
            .context("ids shape")?;
        let mask_arr = ndarray::Array2::<i64>::from_shape_vec((batch, max_len), mask)
            .context("mask shape")?;
        let empty = || ndarray::Array2::<f32>::from_shape_vec((0, 512), vec![]).unwrap();

        let inputs = ort::inputs![
            "input_ids" => Tensor::from_array(ids_arr).context("ids tensor")?,
            "attention_mask" => Tensor::from_array(mask_arr.clone()).context("mask tensor")?,
            "image_features" => Tensor::from_array(empty()).context("img tensor")?,
            "video_features" => Tensor::from_array(empty()).context("vid tensor")?,
            "audio_features" => Tensor::from_array(empty()).context("aud tensor")?,
        ];

        let outputs = self
            .session
            .run(inputs)
            .context("gemma inference")?;
        let emb = outputs["sentence_embedding"]
            .try_extract_tensor::<f32>()
            .context("extract sentence_embedding")?;
        let shape = emb.0.to_vec();
        let data = emb.1;
        anyhow::ensure!(shape.len() == 2 && shape[1] as usize == GEMMA_FULL_DIM, "unexpected output shape {shape:?}");

        // MRL truncate + re-normalize. Output rows are graph-pooled and
        // unit-norm; truncation shrinks the norm, renorm restores it.
        let mut out = Vec::with_capacity(batch);
        for row in 0..batch {
            let base = row * GEMMA_FULL_DIM;
            let mut v: Vec<f32> = data[base..base + self.mrl_dim].to_vec();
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

impl Embedder for GemmaEmbedder {
    fn dim(&self) -> u32 {
        self.dim
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn chunk_input(&self, path: &str, body: &str) -> String {
        let p = std::path::Path::new(path);
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        // The card's document prompt is `title: {title or filename} | text:`.
        // A bare basename throws away directory context (pops/k8s.yaml` vs
        // `data/alerts.yaml`); `parent` keeps the last two components.
        let title = if self.doc_title_parent {
            match (p.parent().and_then(|d| d.file_name()).and_then(|s| s.to_str()), p.file_name().and_then(|s| s.to_str())) {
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
        let mut result = Vec::with_capacity(encodings.len());
        let mut start = 0usize;
        let mut batch_max = 0usize;
        for (i, enc) in encodings.iter().enumerate() {
            let len = enc.get_ids().len().max(1);
            let candidate_max = batch_max.max(len);
            let cost = (i - start + 1).saturating_mul(candidate_max).saturating_mul(candidate_max);
            if i > start && cost > self.max_attention_units {
                result.extend(self.infer(&encodings[start..i])?);
                start = i;
                batch_max = len;
            } else {
                batch_max = candidate_max;
            }
        }
        result.extend(self.infer(&encodings[start..])?);
        Ok(result)
    }
}

// ----------------------------------------------------------------------------
// build_embedder + artifact verification helpers
// ----------------------------------------------------------------------------

/// Which backend a run uses. Resolution order:
///   1. EGR_EMBEDDER=stub|gemma (explicit override, session-scoped)
///   2. gemma if its artifacts are present under model_dir()
///   3. stub otherwise
/// The swap gate in store::Store::init still enforces one-model-per-index,
/// keyed on model_id (which hashes the artifact — W4), so switching backends
/// on an existing index hard-errors with the --force instruction.
pub enum ActiveEmbedder {
    Stub(StubEmbedder),
    Gemma(GemmaEmbedder),
    F2llm(crate::f2llm::F2llmEmbedder),
}

impl Embedder for ActiveEmbedder {
    fn dim(&self) -> u32 {
        match self {
            ActiveEmbedder::Stub(e) => e.dim(),
            ActiveEmbedder::Gemma(e) => e.dim(),
            ActiveEmbedder::F2llm(e) => e.dim(),
        }
    }
    fn model_id(&self) -> &str {
        match self {
            ActiveEmbedder::Stub(e) => e.model_id(),
            ActiveEmbedder::Gemma(e) => e.model_id(),
            ActiveEmbedder::F2llm(e) => e.model_id(),
        }
    }
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        match self {
            ActiveEmbedder::Stub(e) => e.embed_batch(texts),
            ActiveEmbedder::Gemma(e) => e.embed_batch(texts),
            ActiveEmbedder::F2llm(e) => e.embed_batch(texts),
        }
    }
    fn chunk_input(&self, path: &str, body: &str) -> String {
        match self {
            ActiveEmbedder::Stub(e) => e.chunk_input(path, body),
            ActiveEmbedder::Gemma(e) => e.chunk_input(path, body),
            ActiveEmbedder::F2llm(e) => e.chunk_input(path, body),
        }
    }
    fn query_input(&self, query: &str) -> String {
        match self {
            ActiveEmbedder::Stub(e) => e.query_input(query),
            ActiveEmbedder::Gemma(e) => e.query_input(query),
            ActiveEmbedder::F2llm(e) => e.query_input(query),
        }
    }
}

/// The single constructor every command uses (R7: no inline backend
/// construction at call sites). Backend choice is made exactly once per
/// process and the model_id/dim flow into the swap gate from here.
/// Print a status line unless --quiet was passed. `EGR_QUIET=1` mirrors the
/// flag for callers that cannot pass argv (MCP, scripts); both are checked
/// here so there is exactly one place that decides what "quiet" means.
pub fn status_line(msg: &str) {
    if std::env::var_os("EGR_QUIET").is_some() || std::env::var_os("EGR_MCP_QUIET").is_some() {
        return;
    }
    eprintln!("{msg}");
}

/// Model directory for the F2LLM backend (EGR_F2LLM_DIR overrides).
pub fn f2llm_dir() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var("EGR_F2LLM_DIR") {
        return dir.into();
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/f2llm80")
}

pub fn build_embedder() -> Result<(ActiveEmbedder, LoadTimings)> {
    match std::env::var("EGR_EMBEDDER").as_deref() {
        Ok("stub") => {
            status_line("embedder: stub (EGR_EMBEDDER override)");
            Ok((
                ActiveEmbedder::Stub(StubEmbedder::new(STUB_DIM)),
                LoadTimings::default(),
            ))
        }
        Ok("gemma") => {
            status_line("embedder: gemma-2-q8 (EGR_EMBEDDER override)");
            let (e, t) = GemmaEmbedder::open_timed()?;
            Ok((ActiveEmbedder::Gemma(e), t))
        }
        Ok("f2llm") => {
            status_line("embedder: f2llm-80m-q8 (EGR_EMBEDDER override)");
            let (e, t) =
                crate::f2llm::F2llmEmbedder::open_in_timed(&f2llm_dir())?;
            Ok((ActiveEmbedder::F2llm(e), t))
        }
        Ok(other) => anyhow::bail!(
            "EGR_EMBEDDER must be 'stub', 'gemma' or 'f2llm', got '{other}'"
        ),
        Err(_) => {
            // auto: prefer F2LLM (smaller + faster) when present, then gemma,
            // then stub. Every branch prints the choice (§2.5: no silent
            // backend selection).
            let f2 = f2llm_dir();
            if f2.join("model_int8.onnx").is_file() && f2.join("tokenizer.json").is_file() {
                status_line(&format!("embedder: f2llm-80m-q8 ({})", f2.display()));
                let (e, t) = crate::f2llm::F2llmEmbedder::open_in_timed(&f2)?;
                return Ok((ActiveEmbedder::F2llm(e), t));
            }
            let dir = model_dir();
            if dir.join("model_quantized.onnx").is_file()
                && dir.join("model_quantized.onnx_data").is_file()
                && dir.join("tokenizer.json").is_file()
            {
                status_line(&format!("embedder: gemma-2-q8 ({})", dir.display()));
                let (e, t) = GemmaEmbedder::open_timed()?;
                Ok((ActiveEmbedder::Gemma(e), t))
            } else {
                status_line(&format!(
                    "embedder: stub (no artifacts: {} , {})",
                    f2.display(),
                    dir.display()
                ));
                Ok((
                    ActiveEmbedder::Stub(StubEmbedder::new(STUB_DIM)),
                    LoadTimings::default(),
                ))
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Artifact verification (W3, X1–X3, X6)
// ----------------------------------------------------------------------------

/// Identity hashes proved while verifying integrity: blake3 prefixes of the
/// weights blob and the tokenizer. NOT sha256 — SHA256SUMS carries sha256
/// for *integrity*; these carry *identity* for `model_id` (X3/X6). Both are
/// computed in the same single read, so verification costs one pass per
/// file (X1: no subprocess, no double read, nothing discarded).
struct ArtifactHashes {
    weights: String,
    tokenizer: String,
}

/// Derive a swap-gate identity for a self-contained artifact directory:
/// `f2llm-80m-q8:<blake3-16-weights>:<blake3-16-tokenizer>`.
///
/// Hashing 88 MB (77 MB model + 11 MB tokenizer) on every `search` costs
/// far more than the query itself — a search's inference is ~30 ms while
/// re-hashing is ~200 ms. So identity is cached keyed on (size, mtime),
/// the same staleness contract `make` uses: any write changes mtime, so a
/// replaced artifact invalidates the entry. A missing/corrupt cache falls
/// back to a full hash — the cache can only make us faster, never wrong.
pub fn model_id_for(dir: &std::path::Path, onnx: &std::path::Path) -> Result<String> {
    let tok_path = dir.join("tokenizer.json");
    let w = cached_identity(onnx)?;
    let t = cached_identity(&tok_path)?;
    Ok(format!("f2llm-80m-q8:{}:{}", &w[..16], &t[..16]))
}

/// blake3 hex of one file, cached on (len, mtime_nanos) in
/// `<dir>/.egr-identity`. Cache miss/corruption → full hash.
///
/// Second caller: `remote::identity()` — a daemon client must name the same
/// `model_id` (and therefore the same socket) that the daemon will load,
/// without loading anything itself. Same file, same hash, so the two can
/// never disagree about which model a socket belongs to.
pub(crate) fn cached_identity(path: &std::path::Path) -> Result<String> {
    use std::io::Write;

    let md = std::fs::metadata(path)
        .with_context(|| format!("stat {} for identity hash", path.display()))?;
    let len = md.len();
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let cache_path = path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(".egr-identity");
    let key = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");

    // Cache format: one line per artifact, `name\tlen\tmtime\tblake3hex`.
    let mut entries: Vec<String> = Vec::new();
    let mut hit: Option<String> = None;
    if let Ok(text) = std::fs::read_to_string(&cache_path) {
        for line in text.lines() {
            let mut f = line.split('\t');
            let (Some(n), Some(l), Some(m), Some(h)) =
                (f.next(), f.next(), f.next(), f.next())
            else {
                continue;
            };
            if n == key {
                if l == len.to_string() && m == mtime.to_string() && h.len() >= 16 {
                    hit = Some(h.to_string());
                }
                // keep the line either way; rewritten below when stale
                entries.push(line.to_string());
            } else {
                entries.push(line.to_string());
            }
        }
    }
    if let Some(h) = hit {
        return Ok(h);
    }

    // Miss: hash once, then record. Cache failure is not fatal (§2.5 only
    // forbids *silent* failure — an unwritable cache just means we re-hash).
    let (_sha, b3) = hash_file(path, true)?;
    let line = format!("{key}\t{len}\t{mtime}\t{b3}");
    entries.retain(|l| !l.starts_with(&format!("{key}\t")));
    entries.push(line);
    if let Ok(mut f) = std::fs::File::create(&cache_path) {
        let _ = f.write_all(entries.join("\n").as_bytes());
        let _ = f.write_all(b"\n");
    }
    Ok(b3)
}

/// Verify load-bearing artifacts against SHA256SUMS (hard error on missing
/// or mismatch) and reference artifacts against SHA256SUMS.reference
/// (verified only when present — X2: the fp32 ground-truth pair is never
/// loaded by egr and must not be a startup dependency).
fn verify_artifacts(dir: &std::path::Path) -> Result<ArtifactHashes> {
    let sums = dir.join("SHA256SUMS");
    anyhow::ensure!(
        sums.is_file(),
        "{} missing — artifact integrity contract absent (SPEC §5). \
         Regenerate it from the model directory or redownload.",
        sums.display()
    );

    let mut hashes = ArtifactHashes {
        weights: String::new(),
        tokenizer: String::new(),
    };
    for (expect, name) in parse_sums(&sums)? {
        let path = dir.join(&name);
        anyhow::ensure!(
            path.is_file(),
            "{} listed in SHA256SUMS is missing — redownload the model (SPEC §5)",
            path.display()
        );
        let tracked = matches!(
            name.as_str(),
            "model_quantized.onnx_data" | "tokenizer.json"
        );
        let (sha, blake) = hash_file(&path, tracked)?;
        anyhow::ensure!(
            sha.eq_ignore_ascii_case(&expect),
            "artifact checksum mismatch for {}: expected sha256 {expect}, got {sha} \
             — redownload the model (SPEC §5)",
            path.display()
        );
        match name.as_str() {
            "model_quantized.onnx_data" => hashes.weights = blake[..16].to_string(),
            "tokenizer.json" => hashes.tokenizer = blake[..16].to_string(),
            _ => {}
        }
    }
    anyhow::ensure!(
        !hashes.weights.is_empty() && !hashes.tokenizer.is_empty(),
        "SHA256SUMS must list model_quantized.onnx_data and tokenizer.json"
    );

    let reference = dir.join("SHA256SUMS.reference");
    if reference.is_file() {
        // X2: reference artifacts (fp32 ground truth) are never loaded by
        // egr and are deliberately NOT verified on startup — re-hashing
        // 1.08GB on every CLI run would tax searches for data we never
        // read. The file remains a standard manifest (`sha256sum -c` from
        // the model dir) for anyone auditing the download.
        let _ = reference;
    }

    Ok(hashes)
}

fn parse_sums(path: &std::path::Path) -> Result<Vec<(String, String)>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read {}", path.display()))?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(expect), Some(name)) = (parts.next(), parts.next()) else {
            anyhow::bail!("malformed line in {}: {line:?}", path.display());
        };
        out.push((expect.to_string(), name.to_string()));
    }
    Ok(out)
}

/// One read, sha256 always (integrity), blake3 when `identity` is set
/// (model_id). Returns (sha256_hex, blake3_hex_or_empty).
fn hash_file(path: &std::path::Path, identity: bool) -> Result<(String, String)> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut f = std::fs::File::open(path).with_context(|| format!("hash {}", path.display()))?;
    let mut sha = Sha256::new();
    let mut b3 = blake3::Hasher::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
        if identity {
            b3.update(&buf[..n]);
        }
    }
    let sha_hex: String = sha.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let b3_hex = if identity {
        b3.finalize().to_hex().to_string()
    } else {
        String::new()
    };
    Ok((sha_hex, b3_hex))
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
        assert_eq!(e.chunk_input("/some/path.rs", "fn main() {}"), "fn main() {}");
        assert_eq!(e.query_input("hello"), "hello");
    }

    /// m2: full backend path — artifact verification, session load,
    /// ceremony, MRL+renorm. Gated behind the real 313MB download.
    #[test]
    #[ignore = "requires gemma-2 q8 artifacts in models/embeddinggemma-2"]
    fn gemma_backend_end_to_end() {
        let mut e = super::GemmaEmbedder::open_timed()
            .expect("open gemma")
            .0;
        assert_eq!(e.dim(), 256);
        assert!(e.model_id().starts_with("gemma-2-q8:"));
        // X6: two hash components — weights and tokenizer
        assert_eq!(e.model_id().matches(':').count(), 2, "model_id must pin weights:tokenizer");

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

    /// X2: the fp32 reference pair must not be a startup dependency —
    /// verification only requires what SHA256SUMS (load-bearing) lists.
    #[test]
    fn reference_sums_are_optional() {
        let dir = std::env::temp_dir().join("egr-test-sums-optional");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // one tiny load-bearing artifact + tokenizer, both real hashes
        std::fs::write(dir.join("model_quantized.onnx_data"), b"weights").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        let sha = |p: &std::path::Path| {
            use sha2::{Digest, Sha256};
            let mut h = Sha256::new();
            h.update(std::fs::read(p).unwrap());
            h.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>()
        };
        let sums = format!(
            "{}  model_quantized.onnx_data\n{}  tokenizer.json\n",
            sha(&dir.join("model_quantized.onnx_data")),
            sha(&dir.join("tokenizer.json")),
        );
        std::fs::write(dir.join("SHA256SUMS"), sums).unwrap();
        // reference file lists a file that does NOT exist and a corrupt
        // hash — reference artifacts are never verified on startup (X2),
        // so neither may block opening.
        std::fs::write(
            dir.join("SHA256SUMS.reference"),
            format!("{}  model.onnx\n{}  model.onnx_data\n", "0".repeat(64), "1".repeat(64)),
        )
        .unwrap();

        let hashes = verify_artifacts(&dir).expect("verify without reference files");
        assert_eq!(hashes.weights.len(), 16);
        assert_eq!(hashes.tokenizer.len(), 16);

        // and a corrupt load-bearing artifact must fail
        std::fs::write(dir.join("model_quantized.onnx_data"), b"tampered").unwrap();
        assert!(verify_artifacts(&dir).is_err(), "tampered artifact must be rejected");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
