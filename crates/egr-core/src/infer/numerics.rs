//! Numerics gate plumbing (ADR-001 §8 gate 1, applied to the runtime seam).
//!
//! The gate itself is a test (`tests::burn_matches_ort_on_probe_texts`) plus
//! the release-binary mode `egr --check-burn vs-ort`; this module holds only
//! the shared arithmetic, so the test and the binary cannot disagree about what
//! "matches" means.
//!
//! The comparison is on L2-normalised vectors, because that is what the index
//! stores — a runtime that produced the right direction with a different norm
//! is a non-issue for egr, and failing on it would be a false negative.

/// ADR-001 §8 gate 1 tolerance. A burn port that cannot clear this is wrong,
/// not merely different: every published weight-only-int8 result on this class
/// clears 0.995, and an f32 flex port of the same weights has no arithmetic
/// excuse to fall below 0.999.
///
/// `allow(dead_code)` on the default build: the gate runs as a feature-build
/// test plus `egr --check-burn vs-ort`, and the tolerance must not be
/// duplicated in either place (one number, one definition).
#[allow(dead_code)]
pub const GATE_MIN_COSINE: f32 = 0.999;

/// Cosine similarity of two equal-length vectors. `None` when the lengths
/// differ (a real failure the caller reports) or either vector is degenerate.
pub fn cosine(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 0.0 || nb <= 0.0 {
        return None;
    }
    Some(dot / (na.sqrt() * nb.sqrt()))
}

/// Worst-case (minimum) cosine over paired vectors, with the index that
/// produced it so a failure names the text that diverged.
pub fn min_cosine(pairs: &[(Vec<f32>, Vec<f32>)]) -> Option<(usize, f32)> {
    let mut worst: Option<(usize, f32)> = None;
    for (i, (a, b)) in pairs.iter().enumerate() {
        let c = cosine(a, b)?;
        if worst.map(|(_, w)| c < w).unwrap_or(true) {
            worst = Some((i, c));
        }
    }
    worst
}
