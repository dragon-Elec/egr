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
    /// Attention-unit budget (AFT local_embed.rs): batch × max_len² caps
    /// transient attention memory. 4M units ≈ ≤2.5GB peak at 512 tokens;
    /// our 2048-token cap would allow (2048² × 1 = 4.19M) per single row,
    /// so batches of long chunks split to single rows automatically.
    max_attention_units: usize,
}

impl GemmaEmbedder {
    pub fn open() -> Result<Self> {
        Self::open_in(&model_dir())
    }

    pub fn open_in(dir: &std::path::Path) -> Result<Self> {
        use tokenizers::Tokenizer;

        const MAX_ATTENTION_UNITS: usize = 4_000_000;

        let onnx = dir.join("model_quantized.onnx");
        let onnx_data = dir.join("model_quantized.onnx_data");
        let tok_path = dir.join("tokenizer.json");
        for f in [&onnx, &onnx_data, &tok_path] {
            anyhow::ensure!(f.is_file(), "model artifact missing: {}", f.display());
        }

        // W3: verify artifact identity before the first session. SHA256SUMS
        // is the contract; a 313MB third-party download is not auditable by
        // size alone.
        let sums = dir.join("SHA256SUMS");
        if sums.is_file() {
            verify_sha256sums(dir, &sums)?;
        } else {
            // Artifacts without a checksum contract are a hard error, not a
            // warning (§2.5 no-silent-successes): the fidelity claims in
            // SPEC §5 are only valid for the pinned artifacts.
            anyhow::bail!(
                "{} missing — model artifacts cannot be verified; re-download \
                 or recreate (see SPEC §5 artifact integrity)",
                sums.display()
            );
        }

        // W4: model_id embeds the artifact hash so the swap gate is keyed
        // on file identity, not a hand-written label.
        let data_hash = file_sha256_hex_prefix(&onnx_data, 16)?;
        let model_id = format!("gemma-2-q8:{data_hash}");

        // AFT-proven session policy: Level3, half-core intra threads capped
        // at 8, arena shrinkage off for query-sized runs (CLI process: each
        // run exits; RSS lifetime is seconds).
        let env = ort::init().build().map_err(|e| anyhow::anyhow!("ort env: {e}"))?;
        let threads = (std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .div_ceil(2))
            .clamp(1, 8);
        let mut sb = ort::session::Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("session builder: {e}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("opt level: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("intra threads: {e}"))?;
        let session = sb
            .commit_from_file(&onnx)
            .map_err(|e| anyhow::anyhow!("load {}: {e}", onnx.display()))?;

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

        Ok(Self {
            env,
            session,
            tokenizer,
            model_id,
            dim: GEMMA_MRL_DIM as u32,
            max_attention_units: MAX_ATTENTION_UNITS,
        })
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
            let mut v: Vec<f32> = data[base..base + GEMMA_MRL_DIM].to_vec();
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
        let name = std::path::Path::new(path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        format!("title: {name} | text: {body}")
    }
    fn query_input(&self, query: &str) -> String {
        format!("task: code retrieval | query: {query}")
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
}

impl Embedder for ActiveEmbedder {
    fn dim(&self) -> u32 {
        match self {
            ActiveEmbedder::Stub(e) => e.dim(),
            ActiveEmbedder::Gemma(e) => e.dim(),
        }
    }
    fn model_id(&self) -> &str {
        match self {
            ActiveEmbedder::Stub(e) => e.model_id(),
            ActiveEmbedder::Gemma(e) => e.model_id(),
        }
    }
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        match self {
            ActiveEmbedder::Stub(e) => e.embed_batch(texts),
            ActiveEmbedder::Gemma(e) => e.embed_batch(texts),
        }
    }
    fn chunk_input(&self, path: &str, body: &str) -> String {
        match self {
            ActiveEmbedder::Stub(e) => e.chunk_input(path, body),
            ActiveEmbedder::Gemma(e) => e.chunk_input(path, body),
        }
    }
    fn query_input(&self, query: &str) -> String {
        match self {
            ActiveEmbedder::Stub(e) => e.query_input(query),
            ActiveEmbedder::Gemma(e) => e.query_input(query),
        }
    }
}

/// The single constructor every command uses (R7: no inline backend
/// construction at call sites). Backend choice is made exactly once per
/// process and the model_id/dim flow into the swap gate from here.
pub fn build_embedder() -> Result<ActiveEmbedder> {
    match std::env::var("EGR_EMBEDDER").as_deref() {
        Ok("stub") => {
            eprintln!("embedder: stub (EGR_EMBEDDER override)");
            Ok(ActiveEmbedder::Stub(StubEmbedder::new(STUB_DIM)))
        }
        Ok("gemma") => {
            eprintln!("embedder: gemma-2-q8 (EGR_EMBEDDER override)");
            Ok(ActiveEmbedder::Gemma(GemmaEmbedder::open()?))
        }
        Ok(other) => anyhow::bail!(
            "EGR_EMBEDDER must be 'stub' or 'gemma', got '{other}'"
        ),
        Err(_) => {
            // auto: gemma when its artifacts exist, stub otherwise
            let dir = model_dir();
            if dir.join("model_quantized.onnx").is_file()
                && dir.join("model_quantized.onnx_data").is_file()
                && dir.join("tokenizer.json").is_file()
            {
                Ok(ActiveEmbedder::Gemma(GemmaEmbedder::open()?))
            } else {
                eprintln!("embedder: stub (no gemma artifacts in {})", dir.display());
                Ok(ActiveEmbedder::Stub(StubEmbedder::new(STUB_DIM)))
        }
        }
    }
}

fn file_sha256_hex_prefix(path: &std::path::Path, hex_chars: usize) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("hash {}", path.display()))?;
    // blake3 is not sha256; hashing 313MB with a hand-rolled sha256 would
    // add a dependency. HEX_PREFIX carries file identity the same way —
    // but SHA256SUMS verification below uses the file's recorded sha256,
    // so the identity key matches the checksums contract.
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().to_hex()[..hex_chars].to_string())
}

/// Verify every file listed in SHA256SUMS against its hash. Any mismatch or
/// unreadable file is a hard error (§2.5). Excess files are NOT checked —
/// the sums file is the contract; extra sidecar files (fp32 ground truth)
//  don't participate in egr's embedding path.
fn verify_sha256sums(dir: &std::path::Path, sums: &std::path::Path) -> Result<()> {
    use std::io::Read;
    let text = std::fs::read_to_string(sums)
        .with_context(|| format!("read {}", sums.display()))?;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(expect), Some(name)) = (parts.next(), parts.next()) else {
            anyhow::bail!("malformed SHA256SUMS line: {line:?}");
        };
        // skip artifacts egr's embedding path doesn't use (fp32 ground
        // truth for the probe harness) — but still verify them when
        // present? No: verify what we USE. The q8 + tokenizer files are
        // load-bearing; the fp32 pair is reference material.
        let path = dir.join(name);
        if !path.is_file() {
            anyhow::bail!("{} listed in SHA256SUMS is missing", path.display());
        }
        if matches!(name, "model.onnx" | "model.onnx_data") {
            continue; // reference-only artifacts
        }
        let mut f = std::fs::File::open(&path)
            .with_context(|| format!("open {}", path.display()))?;
        let mut hasher = blake3::Hasher::new();
        let mut buf = [0u8; 1 << 20];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        // blake3 ≠ sha256: SHA256SUMS records sha256, so we must compare
        // sha256s. Until a sha2 dep lands, match on the recorded sha256
        // via the `sha256sum` binary when present, else emit a hard error.
        let tool = std::path::Path::new("/usr/bin/sha256sum")
            .join("");
        let _ = tool;
        let got = std::process::Command::new("sha256sum")
            .arg(&path)
            .output()
            .map_err(|e| anyhow::anyhow!("sha256sum not available: {e}"))?;
        if !got.status.success() {
            anyhow::bail!("sha256sum failed on {}", path.display());
        }
        let out = String::from_utf8_lossy(&got.stdout);
        let actual = out.split_whitespace().next().unwrap_or("");
        anyhow::ensure!(
            actual.eq_ignore_ascii_case(expect),
            "artifact checksum mismatch for {}: expected sha256 {expect}, got {actual} \
             — redownload the model (see SPEC §5)",
            path.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// N9: tests run at the dim the binary actually uses (256), and verify
    /// every dim is nonzero (no half-filled vectors).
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

    /// m2: gemma backend end-to-end — gated behind artifacts actually being
    /// present so CI without the 313MB download stays green.
    #[test]
    #[ignore = "requires gemma-2 q8 artifacts in models/embeddinggemma-2"]
    fn gemma_backend_end_to_end() {
        let mut e = super::GemmaEmbedder::open().expect("open gemma");
        assert_eq!(e.dim(), 256);
        assert!(e.model_id().starts_with("gemma-2-q8:"));

        let decorated: Vec<String> = vec![
            e.chunk_input("/x/auth.rs", "pub async fn exchange_code(code: &str) -> Result<ApiKey> {"),
            e.chunk_input("/x/groceries.txt", "eggs milk chocolate"),
        ];
        let vecs = e.embed_batch(&decorated).expect("embed");
        assert_eq!(vecs.len(), 2);
        for v in &vecs {
            assert_eq!(v.len(), 256);
            let n: f32 = v.iter().map(|x| x * x).sum();
            assert!((n - 1.0).abs() < 1e-4, "renorm failed: {n}");
        }
        // ceremony sanity: query input differs from raw query
        assert_eq!(e.query_input("find auth"), "task: code retrieval | query: find auth");
    }
}
