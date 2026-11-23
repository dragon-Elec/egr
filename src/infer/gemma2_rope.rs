//! Gemma-2's RoPE tables, sized to the sequence actually forwarded.
//!
//! ## Why this is not built at load any more
//! The tables are two `[len, head_dim]` f32 pairs (cos and sin), for the
//! sliding head (256) and the full head (512). Sizing them from the resolved
//! token limit meant `EGR_MAX_TOKENS=262144` allocated
//! `262144 × (256 + 512) × 4 B × 2 ≈ 1.6 GB` at load — a documented flag with
//! an OOM behind it, for a path whose chunker caps text at
//! `CHUNK_MAX_CHARS = 2000` chars (~510 tokens). The measurements that make
//! this absurd are in the gemma notes: the largest pair ever measured is 1,397
//! tokens and the default cap is 2,048.
//!
//! So the tables grow to the sequence the caller actually forwards, in powers
//! of two from [`ROPE_MIN`]. A 700-token batch holds a 1024-row table (6.3 MB
//! for both head sizes, cos and sin) instead of 1.6 GB, and a longer batch
//! simply grows it once.
//!
//! The policy limit is still enforced — but by the caller, in
//! [`super::gemma2_rt::Model::forward_tap`], where the refusal can name
//! `EGR_MAX_TOKENS` and the arithmetic. This module has no opinion about what
//! a caller is allowed to ask for; it only refuses to build what cannot fit.
//!
//! ## Numerics
//! Identical to the load-time version by construction: the same
//! `inv_freq = 1 / theta^(2i/dim)`, the same `cat(freqs, freqs)` at full head
//! width so `rotate_half` rotates the first half against the second. Every row
//! of a longer table is a pure function of its position, so growing the table
//! cannot change a row that was already computed.

use std::sync::Mutex;

use burn::tensor::{Device, Tensor, TensorData};

use super::gemma2_rt::{HEAD_DIM_GLOBAL, HEAD_DIM_LOCAL};

/// Smallest table length built. Covers the shipped chunk cap (~510 tokens) so
/// the common run never rebuilds, and keeps the first allocation trivial
/// (512 × 768 × 4 B × 2 ≈ 3.1 MB).
const ROPE_MIN: usize = 512;

/// One built table set. `len` is the number of positions it covers.
pub(crate) struct Rope {
    pub(crate) cos_local: Tensor<2>,
    pub(crate) sin_local: Tensor<2>,
    pub(crate) cos_global: Tensor<2>,
    pub(crate) sin_global: Tensor<2>,
    len: usize,
}

/// `inv_freq[i] = 1 / theta^(2i/dim)`, `emb = cat(freqs, freqs)` at FULL head
/// width, so `rotate_half` rotates the first half against the second.
fn tables_for(theta: f64, dim: usize, len: usize, device: &Device) -> (Tensor<2>, Tensor<2>) {
    let half = dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| (1.0 / theta.powf((2.0 * i as f64) / dim as f64)) as f32)
        .collect();
    let inv_freq: Tensor<1> = Tensor::from_data(TensorData::new(inv, [half]), device);
    let pos: Vec<f32> = (0..len).map(|p| p as f32).collect();
    let pos: Tensor<1> = Tensor::from_data(TensorData::new(pos, [len]), device);
    let freqs = pos.reshape([len, 1]) * inv_freq.reshape([1, half]);
    let emb = Tensor::cat(vec![freqs.clone(), freqs], 1);
    (emb.clone().cos(), emb.sin())
}

/// `x * cos + rotate_half(x) * sin`, cos/sin shaped `[seq, head_dim]`.
pub(super) fn apply_rope(x: Tensor<4>, cos: Tensor<2>, sin: Tensor<2>) -> Tensor<4> {
    let [_, _, seq, dim] = x.dims();
    let half = dim / 2;
    let cos = cos.slice([0..seq]).reshape([1, 1, seq, dim]);
    let sin = sin.slice([0..seq]).reshape([1, 1, seq, dim]);
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.clone().narrow(3, half, half);
    // rotate_half(x) = cat(-x2, x1)
    let rotated = Tensor::cat(vec![x2.neg(), x1], 3);
    x * cos + rotated * sin
}

/// RoPE tables that grow to the longest sequence forwarded so far.
///
/// `Mutex` rather than a load-time build because `forward` takes `&self` (the
/// runtime seam's signature) and the whole point is to build from usage. The
/// lock is held only while a table set is cloned out, never across a forward,
/// and the shipped path is one serial queue (SPEC §2.1), so contention is not
/// structurally possible — the mutex is here for the `Sync` bound, not speed.
pub struct RopeCache {
    inner: Mutex<Option<Rope>>,
    cos_theta: f64,
    global_theta: f64,
    /// Policy ceiling. The caller refuses `seq` above this before asking, so a
    /// table is only ever built for a length that can be used.
    cap: usize,
    device: Device,
}

impl RopeCache {
    pub fn new(cos_theta: f64, global_theta: f64, cap: usize, device: &Device) -> Self {
        Self {
            inner: Mutex::new(None),
            cos_theta,
            global_theta,
            cap,
            device: device.clone(),
        }
    }

    /// The `(cos_local, sin_local, cos_global, sin_global)` set covering `seq`.
    ///
    /// Grows in powers of two and never shrinks: a later short batch reuses the
    /// long table (slicing is what `apply_rope` already does). Returning clones
    /// of burn tensors is cheap — they are handle copies, not buffer copies.
    pub(crate) fn for_seq(&self, seq: usize) -> Rope {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            // A poisoned lock here can only mean a panic during a build, and
            // the assignment happens after the build completes, so the value is
            // either the previous complete set or `None`. Recovering is safe;
            // saying so out loud is what constraint 6 asks for.
            Err(poisoned) => {
                eprintln!("[gemma2_rope] table lock was poisoned; rebuilding from the last set");
                poisoned.into_inner()
            }
        };
        // `cap` is `max_seq` from the token-limit policy, and the caller
        // refuses `seq > cap` before it gets here (`Model::forward_tap`). The
        // assert makes that contract fail loudly rather than panicking later
        // inside `apply_rope`'s slice — and it is why this function needs no
        // `Result`.
        assert!(
            seq <= self.cap,
            "gemma2_rope: seq {seq} exceeds the {} limit the policy set; the caller must \
             refuse it first",
            self.cap
        );
        // Always >= seq (pow2(seq) >= seq and cap >= seq), so `apply_rope`'s
        // `slice(0..seq)` can never run off the end.
        let need = seq.next_power_of_two().max(ROPE_MIN).min(self.cap);
        let rebuild = guard.as_ref().is_none_or(|r| r.len < need);
        if rebuild {
            let (cos_local, sin_local) =
                tables_for(self.cos_theta, HEAD_DIM_LOCAL, need, &self.device);
            let (cos_global, sin_global) =
                tables_for(self.global_theta, HEAD_DIM_GLOBAL, need, &self.device);
            *guard = Some(Rope {
                len: need,
                cos_local,
                sin_local,
                cos_global,
                sin_global,
            });
        }
        let r = guard.as_ref().expect("just built");
        Rope {
            cos_local: r.cos_local.clone(),
            sin_local: r.sin_local.clone(),
            cos_global: r.cos_global.clone(),
            sin_global: r.sin_global.clone(),
            len: r.len,
        }
    }

    /// Positions currently built. `0` before the first forward.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.inner
            .lock()
            .map(|g| g.as_ref().map_or(0, |r| r.len))
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole point: a 262144 token limit must NOT mean 1.6 GB of tables.
    /// Building for a 700-token forward yields the next power of two above 512,
    /// not the ceiling.
    #[test]
    fn tables_are_sized_to_use_not_to_the_token_ceiling() {
        let cache = RopeCache::new(10_000.0, 1_000_000.0, 262_144, &Device::flex());
        assert_eq!(cache.len(), 0, "nothing is built before the first forward");
        let r = cache.for_seq(700);
        assert_eq!(cache.len(), 1024, "700 rounds up to 1024, not 262144");

        // MEASURED, not argued: read the element counts back off the tensors.
        // At the 262144 policy ceiling the same four tensors would be
        // 262144 × (256 + 512) f32 × 2 = 1.6 GB, and `EGR_MAX_TOKENS=262144`
        // is a documented, accepted flag — so that allocation was reachable.
        let elems = |t: &Tensor<2>| t.dims().iter().product::<usize>();
        let bytes = (elems(&r.cos_local)
            + elems(&r.sin_local)
            + elems(&r.cos_global)
            + elems(&r.sin_global))
            * 4;
        let ceiling_bytes = 262_144 * (HEAD_DIM_LOCAL + HEAD_DIM_GLOBAL) * 4 * 2;
        eprintln!(
            "rope tables for a 700-token forward: {} B (ceiling would be {} B, {:.0}x)",
            bytes,
            ceiling_bytes,
            ceiling_bytes as f64 / bytes as f64
        );
        assert_eq!(bytes, 1024 * (HEAD_DIM_LOCAL + HEAD_DIM_GLOBAL) * 4 * 2);
        assert!(bytes < 8 << 20, "under 8 MiB, was {bytes} B");
        assert!(
            ceiling_bytes / bytes >= 250,
            "the saving that motivates this module"
        );
    }

    /// The refactor's correctness bar: a row of a longer table must be
    /// BIT-IDENTICAL to the same row of a shorter one.
    ///
    /// This is the entire safety argument for sizing from use instead of from
    /// the token cap. Every row is a pure function of its position —
    /// `cos(p / theta^(2i/d))` — so growing the table cannot perturb a row that
    /// was already computed, and a 700-token batch scores exactly as it did
    /// when the table was 262144 rows long. If this test ever fails, the
    /// "identical numerics, less memory" claim in the module docs is false.
    #[test]
    fn a_grown_table_reproduces_the_shorter_tables_rows_exactly() {
        let d = Device::flex();
        let (c512, s512) = tables_for(10_000.0, HEAD_DIM_LOCAL, 512, &d);
        let (c1024, _) = tables_for(10_000.0, HEAD_DIM_LOCAL, 1024, &d);

        let short: Vec<f32> = c512.into_data().try_to_vec::<f32>().expect("cos 512");
        let long: Vec<f32> = c1024.into_data().try_to_vec::<f32>().expect("cos 1024");
        let row = HEAD_DIM_LOCAL;
        assert_eq!(long.len(), 1024 * row, "1024 rows at full head width");
        // Every one of the 512 shared rows, bit for bit.
        assert_eq!(
            short.as_slice(),
            &long[..512 * row],
            "growing the table changed an already-computed row"
        );
        let _ = s512;
    }

    /// Growth is monotone and not repeated: the second short call must reuse
    /// the set the long one built, and a longer call must grow exactly once.
    #[test]
    fn growth_is_monotone_and_idempotent() {
        let cache = RopeCache::new(10_000.0, 1_000_000.0, 262_144, &Device::flex());
        let _ = cache.for_seq(200);
        assert_eq!(
            cache.len(),
            ROPE_MIN,
            "shorter than the floor still builds it"
        );
        let _ = cache.for_seq(100);
        assert_eq!(cache.len(), ROPE_MIN, "a shorter batch reuses the table");
        let _ = cache.for_seq(2000);
        assert_eq!(cache.len(), 2048, "a longer batch grows it once");
        let _ = cache.for_seq(1500);
        assert_eq!(cache.len(), 2048, "and does not grow again");
    }

    /// The cap is a hard ceiling: a legal request at the cap builds exactly the
    /// cap, never past it. `seq > cap` is the caller's contract to refuse, so
    /// it is an assert here rather than a 1.6 GB allocation.
    #[test]
    fn the_cap_bounds_the_table() {
        let cache = RopeCache::new(10_000.0, 1_000_000.0, 1024, &Device::flex());
        let _ = cache.for_seq(1024);
        assert_eq!(cache.len(), 1024, "a request at the cap builds the cap");
    }

    /// A cap smaller than the floor still wins: the table is never built bigger
    /// than the policy allows, even though `ROPE_MIN` normally rounds up.
    #[test]
    fn a_small_cap_wins_over_the_rounding_floor() {
        let cache = RopeCache::new(10_000.0, 1_000_000.0, 64, &Device::flex());
        let _ = cache.for_seq(64);
        assert_eq!(cache.len(), 64, "the policy ceiling caps the floor too");
    }

    /// Asking past the cap is a programming error the caller must prevent; it
    /// fails loudly instead of building a table it was told not to hold or
    /// panicking later inside `apply_rope`.
    #[test]
    #[should_panic(expected = "exceeds the 1024 limit")]
    fn asking_past_the_cap_is_a_loud_contract_violation() {
        let cache = RopeCache::new(10_000.0, 1_000_000.0, 1024, &Device::flex());
        let _ = cache.for_seq(4096);
    }
}
