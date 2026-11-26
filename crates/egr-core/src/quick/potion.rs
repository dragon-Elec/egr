//! Static filter for `egr quick`: potion-code-16M-v2 int8 ONNX, staged at
//! `models/potion/` (SHA256SUMS-verified before load — no hash dance here,
//! the same contract as every other backend, SPEC §5.5).
//!
//! Tiny by design, and the whole reason `quick` can afford a pass over every
//! chunk of a foreign tree: ~880 chunks/s at ~500k tok/s on 6 cores, against
//! f2llm's ~2k tok/s. The graph is 16 MB, mean-pooled and L2-normalized
//! in-graph, attention is linear (no S² term to fear), and embeddings are
//! 256-dim.
//!
//! **Two artifact-level gotchas, both measured and deliberate:**
//!   1. `no_truncation()` is MANDATORY. The shipped tokenizer config sets
//!      `truncation.max_length=512`, and 82% of `quick`'s chunks exceed it —
//!      the default would silently hide ~28% of corpus tokens while the graph
//!      accepts any sequence length.
//!   2. The tokenizer is WordPiece and the ONNX export takes plain `input_ids`
//!      + `attention_mask` (no token_type_ids, no CLS/SEP special-token
//!      hoisting): a query and a document tokenize by the same rule, which is
//!      what a "static filter" needs (symmetric model, not Qwen-style
//!      asymmetric ceremony).
//!
//! Batch-size policy: fixed 64 (`POTION_BATCH_ROWS`). This model's attention
//! is linear, so the f2llm attention-unit budget does not apply; 64 rows
//! measured ~880 chunks/s with no measurable RSS penalty at
//! dim=256 (64*256 f32 ≈ 64 KB per buffer).

use anyhow::{Context, Result};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

/// Rows per inference. Fixed: batching differences are a benchmark question,
/// not a RAM concern here (see module docs for the measured number's context).
/// `pub(crate)`: `run` pages bodies in exactly this unit so the corpus text
/// exists once (arena) plus ≤batch rows of transient copies, never twice.
pub(crate) const POTION_BATCH_ROWS: usize = 64;
/// Fixed by the graph (`embeddings` output dim).
pub(crate) const POTION_DIM: usize = 256;

/// The potion artifact directory.
///
/// This used to repeat the env+default rule here (`EGR_POTION_DIR`, else
/// `repo_root()/models/potion`), which meant `EGR_MODELS_DIR` and the XDG
/// fallback could never reach `quick --locator`. It asks the registry entry
/// instead, like every other model: one statement of where potion lives.
pub(crate) fn potion_dir() -> std::path::PathBuf {
    potion_spec().dir()
}

/// The potion entry, or a refusal naming every models path tried.
fn potion_spec() -> &'static crate::models::registry::ModelSpec {
    crate::models::registry::by_cli_name("potion")
        .expect("the registry always carries `potion`")
}

/// True when the static-filter artifact is staged; otherwise prints the ONE
/// skip line and returns false. The single convention for `quick` tests, which
/// all open potion before anything else.
///
/// Presence only (`is_file`), deliberately: a staged-but-broken file must run
/// the test and fail, so "no weights on this checkout" (skip) stays
/// distinguishable from "weights that do not work" (failure). Never a
/// swallowed load error.
#[cfg(test)]
pub(crate) fn staged_or_skip() -> bool {
    let model = potion_dir().join("model_int8.onnx");
    if model.is_file() {
        return true;
    }
    eprintln!(
        "skipped: potion artifact absent at {} — stage models/potion, or set \
         EGR_POTION_DIR / EGR_REPO_ROOT to a checkout that has it",
        model.display()
    );
    false
}

pub(crate) struct PotionEmbedder {
    /// Dropped after the Session's lifetime in every path; ort requires the
    /// Environment to outlive Sessions (UB otherwise).
    #[allow(dead_code)]
    env: ort::environment::Environment,
    session: Session,
    /// `pub(crate)`: the tests assert `no_truncation()` semantics through the
    /// real tokenizer (a >512-token body must tokenize to >512 ids).
    pub(crate) tokenizer: tokenizers::Tokenizer,
}

impl PotionEmbedder {
    pub(crate) fn open() -> Result<Self> {
        // The loud lookup: `quick` is the command a foreign tree is searched
        // with, so "no models anywhere" must name the three places it looked in
        // rather than one path a stale bake guessed.
        let dir = potion_spec().dir_or_refuse()?;
        let onnx = dir.join("model_int8.onnx");
        let tok_path = dir.join("tok_onnx.json");
        for f in [&onnx, &tok_path] {
            anyhow::ensure!(
                f.is_file(),
                "potion artifact missing: {} — see models/potion/ (quick needs the staged \
                 static-filter model; `egr index` + `egr search` do not)",
                f.display()
            );
        }
        // SHA256SUMS-verified integrity, same contract as the other backends
        // (§5.5). This run is headed for a foreign tree; a swapped artifact
        // would change every cosine, so pin it before the session load.
        let sums = dir.join("SHA256SUMS");
        anyhow::ensure!(
            sums.is_file(),
            "{} missing — artifact integrity contract absent",
            sums.display()
        );
        let mut expected = std::collections::HashMap::new();
        for line in std::fs::read_to_string(&sums)?.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_whitespace();
            if let (Some(h), Some(n)) = (parts.next(), parts.next()) {
                expected.insert(n.to_string(), h.to_ascii_lowercase());
            }
        }
        for (name, want) in &expected {
            let p = dir.join(name);
            let mut f = std::fs::File::open(&p).with_context(|| format!("hash {}", p.display()))?;
            use sha2::{Digest, Sha256};
            use std::io::Read;
            let mut sha = Sha256::new();
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = f.read(&mut buf[..])?;
                if n == 0 {
                    break;
                }
                sha.update(&buf[..n]);
            }
            let got: String = sha.finalize().iter().map(|b| format!("{b:02x}")).collect();
            anyhow::ensure!(
                got == *want,
                "artifact checksum mismatch for {}: expected sha256 {want}, got {got} \
                 — redownload the model (SPEC §5)",
                p.display()
            );
        }
        // Both files must be listed, not just "some file verified".
        anyhow::ensure!(
            expected.contains_key("model_int8.onnx") && expected.contains_key("tok_onnx.json"),
            "SHA256SUMS must pin model_int8.onnx and tok_onnx.json"
        );

        // Shared process environment — one ort env per process (see
        // crate::ortenv); potion + f2llm coexist in `quick`.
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
        let session = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!("session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("opt level: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("intra threads: {e}"))?
            .commit_from_file(&onnx)
            .map_err(|e| anyhow::anyhow!("load {}: {e}", onnx.display()))?;

        let mut tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", tok_path.display()))?;
        // See module docs: the config ships max_length=512 and most chunks
        // exceed it; the graph accepts any sequence length, so truncation
        // would be a silent recall cut, not a safety rail. (No
        // `no_truncation()` builder in tokenizers 0.22; `None` IS
        // no-truncation.)
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow::anyhow!("clear truncation: {e}"))?;
        Ok(Self {
            env,
            session,
            tokenizer,
        })
    }

    fn infer(&mut self, encodings: &[tokenizers::Encoding]) -> Result<Vec<Vec<f32>>> {
        let batch = encodings.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        let max_len = encodings
            .iter()
            .map(|e| e.get_ids().len())
            .max()
            .unwrap_or(0)
            .max(1);
        anyhow::ensure!(max_len >= 1, "empty encoding");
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
        let inputs = ort::inputs![
            "input_ids" => Tensor::from_array(ids_arr).context("ids tensor")?,
            "attention_mask" => Tensor::from_array(mask_arr).context("mask tensor")?,
        ];
        let outputs = self.session.run(inputs).context("potion inference")?;
        let emb = outputs["embeddings"]
            .try_extract_tensor::<f32>()
            .context("extract embeddings")?;
        let (shape, data) = (emb.0.to_vec(), emb.1);
        anyhow::ensure!(
            shape.len() == 2 && shape[1] as usize == POTION_DIM,
            "unexpected embeddings shape {shape:?}, expected [batch,{POTION_DIM}]"
        );
        let mut out = Vec::with_capacity(batch);
        for row in 0..batch {
            let base = row * POTION_DIM;
            let v: Vec<f32> = data[base..base + POTION_DIM].to_vec();
            anyhow::ensure!(
                v.iter().all(|x| x.is_finite()),
                "potion returned a non-finite embedding at row {row}"
            );
            out.push(v);
        }
        Ok(out)
    }

    /// Embed chunk bodies (any order); returns one 256-dim row per body,
    /// L2-normalized by the graph.
    pub(crate) fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for page in texts.chunks(POTION_BATCH_ROWS) {
            let refs: Vec<&str> = page.iter().map(String::as_str).collect();
            let encodings = self
                .tokenizer
                .encode_batch(refs, true)
                .map_err(|e| anyhow::anyhow!("tokenize batch: {e}"))?;
            anyhow::ensure!(encodings.len() == page.len(), "tokenizer dropped rows");
            for (i, e) in encodings.iter().enumerate() {
                anyhow::ensure!(
                    !e.get_ids().is_empty(),
                    "empty tokenization — the chunker must never emit empty text"
                );
                let _ = i;
            }
            out.extend(self.infer(&encodings)?);
        }
        Ok(out)
    }

    pub(crate) fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        let encodings = self
            .tokenizer
            .encode_batch(vec![query], false)
            .map_err(|e| anyhow::anyhow!("tokenize query: {e}"))?;
        Ok(self.infer(&encodings)?.remove(0))
    }
}
