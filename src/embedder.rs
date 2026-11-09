//! Embedder trait + deterministic stub backend.
//!
//! The trait is the contract the real `ort`+gemma backend (milestone 2)
//! implements. The stub produces stable pseudo-random unit vectors from a
//! blake3 hash of the text — plumbing-accurate (same dim, same batching,
//! same normalization path) so the storage/search stack is fully testable
//! before any model download.

pub trait Embedder: Send + Sync {
    fn dim(&self) -> u32;
    fn model_id(&self) -> &str;
    fn embed_batch(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>>;
}

/// Deterministic stub: hash(text) → seed → unit vector.
/// NOT semantic — proximity in this space is meaningless; it exists to
/// exercise the pipeline and prove scan/score/merge correctness.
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
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            let mut v = vec![0f32; self.dim as usize];
            let mut off = 0usize;
            // 4 hash rounds to fill the vector with independent bits
            for round in 0..4u8 {
                let h = blake3::hash(&[t.as_bytes(), &[round]].concat());
                for b in h.as_bytes() {
                    if off >= v.len() {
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

    #[test]
    fn deterministic_and_normalized() {
        let mut e = StubEmbedder::new(320);
        let a = e.embed_batch(&["hello".into()]).unwrap();
        let b = e.embed_batch(&["hello".into()]).unwrap();
        let n: f32 = a[0].iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-4);
        assert_eq!(a, b);
    }
}
