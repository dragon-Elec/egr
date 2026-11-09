//! Embedder trait + deterministic stub backend.
//!
//! The trait is the contract the real ONNX model (milestone 2) implements.
//! The stub produces stable pseudo-random unit vectors from blake3 hashes —
//! plumbing-accurate (same dim, batching, normalization) so the storage and
//! search stack is fully testable before any model download.

pub trait Embedder: Send + Sync {
    fn dim(&self) -> u32;
    fn model_id(&self) -> &str;
    fn embed_batch(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>>;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// N9: tests run at the dim the binary actually uses (256), and verify
    /// every dim is nonzero (no half-filled vectors).
    #[test]
    fn fill_all_dims_at_runtime_dim() {
        let dim = 256u32; // must match STUB_DIM in main.rs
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
}
