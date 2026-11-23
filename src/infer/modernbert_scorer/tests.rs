//! The hs1-on-burn gate.
//!
//! A cross-encoder's gate is **LOGITS**, not vectors: `numerics::GATE_MIN_COSINE`
//! compares embeddings and does not apply. Two implementations are enough to
//! gate a port, so this compares burn against ORT on the same token ids and
//! reports the three numbers that matter:
//!
//!   1. cosine of the two logit vectors,
//!   2. exact agreement of the ranking, per query,
//!   3. max absolute logit delta.
//!
//! The fixture is `bench/hs-rerank-1/results/hs1_ort_logits.json`, produced by
//! `make_logit_fixture.py` from ORT on the committed probe pools: 24 queries,
//! 3 candidates each, so ranking agreement is measured WITHIN a query — the
//! order a judge actually decides.
//!
//! # What a pass means, and what it does not
//!
//! A ranking disagreement is a FAILED gate even when the cosine is 0.9999: the
//! consumer only reads order (`judge.rs`), so a pair that swaps is a wrong
//! answer regardless of how close the numbers look. The tolerance is therefore
//! stated, not tuned — see [`GATE_MAX_ABS_DELTA`].
//!
//! Skipped (with a printed reason) when the artifact or the fixture is absent:
//! this stays a real unit test on a box with the weights, and does not become a
//! false failure on one without them.

use super::*;

/// Max |logit delta| accepted. f32 vs f16-stored weights and a different
/// softmax/matmul kernel order put a real floor under this; measured on numpy
/// against ORT at 2.5e-2 (the residual was F16 storage, not architecture), so
/// 5e-2 leaves the kernel difference room without hiding a swapped pair — the
/// median per-query logit spread in the fixture is 5.45, i.e. ~100x this.
const GATE_MAX_ABS_DELTA: f32 = 5e-2;
/// Cosine below this is a failure on the vector as a whole.
const GATE_MIN_LOGIT_COSINE: f32 = 0.999;

struct Fixture {
    groups: Vec<Group>,
}

struct Group {
    query: String,
    candidates: Vec<Candidate>,
}

struct Candidate {
    ids: Vec<u32>,
    mask: Vec<u32>,
    /// ORT's raw logit — the reference.
    logit: f32,
}

/// Minimal reader for the fixture. It is a fixed shape we generated, so a
/// tolerant JSON walk is honest here; anything unexpected is an error rather
/// than a default, because a silently-empty fixture would gate nothing.
fn read_fixture(path: &std::path::Path) -> anyhow::Result<Fixture> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("read {}: {e}", path.display()))?;
    let root =
        crate::proto::parse(&text).map_err(|e| anyhow::anyhow!("parse {}: {e}", path.display()))?;
    let obj = root
        .as_obj()
        .ok_or_else(|| anyhow::anyhow!("fixture root is not an object"))?;
    let groups_v = obj
        .iter()
        .find(|(k, _)| k == "groups")
        .map(|(_, v)| v)
        .and_then(|v| v.as_arr())
        .ok_or_else(|| anyhow::anyhow!("fixture has no `groups` array"))?;
    let mut groups = Vec::with_capacity(groups_v.len());
    for (gi, g) in groups_v.iter().enumerate() {
        let go = g
            .as_obj()
            .ok_or_else(|| anyhow::anyhow!("group {gi} is not an object"))?;
        let field = |k: &str| go.iter().find(|(n, _)| n == k).map(|(_, v)| v);
        let query = field("q")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("group {gi}: no query"))?
            .to_string();
        let cands = field("candidates")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| anyhow::anyhow!("group {gi}: no candidates"))?;
        let nums = |v: &crate::proto::Value, what: &str| -> anyhow::Result<Vec<u32>> {
            v.as_arr()
                .ok_or_else(|| anyhow::anyhow!("group {gi}: {what} is not an array"))?
                .iter()
                .map(|x| {
                    x.as_f64()
                        .map(|n| n as u32)
                        .ok_or_else(|| anyhow::anyhow!("group {gi}: non-numeric {what} entry"))
                })
                .collect()
        };
        let mut candidates = Vec::with_capacity(cands.len());
        for (ci, c) in cands.iter().enumerate() {
            let co = c
                .as_obj()
                .ok_or_else(|| anyhow::anyhow!("group {gi} cand {ci}: not an object"))?;
            let f = |k: &str| co.iter().find(|(n, _)| n == k).map(|(_, v)| v);
            candidates.push(Candidate {
                ids: nums(f("ids").ok_or_else(|| anyhow::anyhow!("no ids"))?, "ids")?,
                mask: nums(f("mask").ok_or_else(|| anyhow::anyhow!("no mask"))?, "mask")?,
                logit: f("logit")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| anyhow::anyhow!("no logit"))? as f32,
            });
        }
        groups.push(Group { query, candidates });
    }
    Ok(Fixture { groups })
}

fn cosine(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    if na <= 0.0 || nb <= 0.0 {
        return None;
    }
    Some((dot / (na.sqrt() * nb.sqrt())) as f32)
}

/// Ranking of `-logit` (highest logit first), as candidate indices. Ties are
/// resolved by index so the comparison is deterministic — an unstable sort
/// would make this test flaky rather than wrong-looking.
fn ranking(logits: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx
}

fn fixture_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bench/hs-rerank-1/results/hs1_ort_logits.json")
}

fn weights_path() -> std::path::PathBuf {
    crate::models::registry::judge_spec()
        .dir()
        .join("model.safetensors")
}

/// Skip when the artifact or fixture is not staged: this box does not always
/// carry the 227 MB weights, and a missing fixture is a setup gap, not a bug in
/// the port. The reason is PRINTED so a skipped gate never reads as a pass.
fn skip_reason() -> Option<String> {
    if !weights_path().is_file() {
        return Some(format!("no weights at {}", weights_path().display()));
    }
    if !fixture_path().is_file() {
        return Some(format!("no fixture at {}", fixture_path().display()));
    }
    None
}

/// Encode a fixture candidate as the `Encoding` the seam hands a scorer, so the
/// test exercises `score` (batching, padding, polarity) rather than `forward`.
fn encoding_of(c: &Candidate) -> tokenizers::Encoding {
    tokenizers::Encoding::new(
        c.ids.clone(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        c.mask.clone(),
        Vec::new(),
        Default::default(),
    )
}

/// THE GATE. burn logits vs ORT logits over the banked pairs.
///
/// Runs only under a burn feature build (the scorer does not exist otherwise).
#[test]
fn burn_vulkan_matches_ort_logits() {
    let Some(reason) = skip_reason() else {
        run_logit_gate();
        return;
    };
    eprintln!("SKIP burn_vulkan_matches_ort_logits: {reason}");
}

fn run_logit_gate() {
    let fx = read_fixture(&fixture_path()).expect("fixture parses");
    let device = crate::infer::burn_device::BurnDevice::from_env()
        .expect("device parses")
        .device()
        .expect("device opens");
    let m = ModernBertScorer::load(weights_path().to_str().expect("utf8 path"), &device)
        .expect("load hs1");
    let mut scorer: Box<dyn LoadedScorer> = Box::new(m);

    let mut burn_all = Vec::new();
    let mut ort_all = Vec::new();
    let mut rank_ok = 0usize;
    let mut rank_bad: Vec<String> = Vec::new();
    let mut max_delta = 0f32;

    for g in &fx.groups {
        let encs: Vec<_> = g.candidates.iter().map(encoding_of).collect();
        let out = scorer.score(&encs).expect("score batch");
        let burn: Vec<f32> = out.scores;
        let ort: Vec<f32> = g.candidates.iter().map(|c| c.logit).collect();
        for (b, o) in burn.iter().zip(&ort) {
            max_delta = max_delta.max((b - o).abs());
        }
        if ranking(&burn) == ranking(&ort) {
            rank_ok += 1;
        } else {
            rank_bad.push(format!(
                "{:?}: burn {:?} vs ort {:?} — burn {:.5?} ort {:.5?}",
                &g.query[..g.query.len().min(40)],
                ranking(&burn),
                ranking(&ort),
                burn,
                ort
            ));
        }
        burn_all.extend(burn);
        ort_all.extend(ort);
    }

    let cos = cosine(&burn_all, &ort_all).expect("non-degenerate logits");
    let total = fx.groups.len();
    eprintln!(
        "[gate] burn-vs-ort logits over {} queries / {} pairs: \
         cosine {cos:.7}, ranking {rank_ok}/{total}, max|delta| {max_delta:.4e}",
        total,
        burn_all.len()
    );
    for line in &rank_bad {
        eprintln!("[gate] RANKING DISAGREEMENT {line}");
    }

    assert_eq!(
        rank_ok,
        total,
        "{} of {total} query ranking(s) disagreed — a judge is consumed for its ORDER, so this \
         is a failed gate even at cosine {cos:.7}",
        rank_bad.len()
    );
    assert!(
        cos >= GATE_MIN_LOGIT_COSINE,
        "logit cosine {cos:.7} < {GATE_MIN_LOGIT_COSINE} — the port is not computing the same \
         function"
    );
    assert!(
        max_delta <= GATE_MAX_ABS_DELTA,
        "max |logit delta| {max_delta:.4e} > {GATE_MAX_ABS_DELTA} — within-ranking order can \
         still be right here, but this is beyond a kernel difference"
    );
}

/// The mask polarity and the geometry constants are the two things that produce
/// finite-but-wrong logits rather than an error, so they get their own cheap
/// assertions that run without the 227 MB artifact.
///
/// `window_mask` returns `true` = masked out. A flipped polarity would let every
/// token attend everywhere on "local" layers and still return finite logits;
/// this pins the bits at a few known coordinates.
#[test]
fn window_mask_is_true_outside_the_band() {
    let device = burn::tensor::Device::flex();
    let seq = SLIDING_WINDOW * 2 + 3;
    let m = window_mask(seq, &device);
    assert_eq!(m.dims(), [1, 1, seq, seq]);
    let bits = m
        .into_data()
        .try_to_vec::<bool>()
        .expect("bool mask decodes");
    let at = |q: usize, k: usize| bits[q * seq + k];
    // On the diagonal is always allowed (a token sees itself).
    for q in [0, 1, seq / 2, seq - 1] {
        assert!(!at(q, q), "diagonal ({q},{q}) must be unmasked");
    }
    // Edge of the band, both directions.
    assert!(!at(SLIDING_WINDOW, 0), "k = q - window must be allowed");
    assert!(!at(0, SLIDING_WINDOW), "k = q + window must be allowed");
    // One past it, both directions.
    assert!(
        at(SLIDING_WINDOW + 1, 0),
        "k = q - window - 1 must be masked"
    );
    assert!(
        at(0, SLIDING_WINDOW + 1),
        "k = q + window + 1 must be masked"
    );
    // The far corner is masked, so the band is really a band.
    assert!(at(seq - 1, 0));
}

/// Layer 0 has no `attn_norm` while layers 1..7 do. The forward encodes that as
/// `Option`, and getting it wrong normalises block 0 twice — finite, plausible
/// logits. This pins the *rule* against the real artifact when it is staged.
#[test]
fn layer_zero_is_the_one_without_attn_norm() {
    let Some(reason) = skip_reason() else {
        let st = crate::infer::safetensors::SafetensorsFile::open(&weights_path())
            .expect("open hs1 safetensors");
        let has = |i: usize| {
            st.shape(&format!("model.layers.{i}.attn_norm.weight"))
                .is_some()
        };
        assert!(
            !has(0),
            "layer 0 must have no attn_norm (embeddings.norm plays that role)"
        );
        for i in 1..NUM_LAYERS {
            assert!(has(i), "layer {i} must have an attn_norm");
        }
        // And no learned position table: `sans_pos` is the whole reason the
        // port is RoPE-only.
        for forbidden in [
            "model.embeddings.position_embeddings.weight",
            "model.position_embeddings.weight",
        ] {
            assert!(
                st.shape(forbidden).is_none(),
                "{forbidden} exists — this checkpoint is not `sans_pos` and the port would be \
                 missing a position signal"
            );
        }
        return;
    };
    eprintln!("SKIP layer_zero_is_the_one_without_attn_norm: {reason}");
}

/// `rope_tables` must place `cos`/`sin` at FULL head width so `rotate_half`
/// rotates the first half against the second. A half-width table (the NeoX
/// convention) is the same size and silently rotates the wrong pairs.
#[test]
fn rope_tables_are_full_width_and_match_the_analytic_values() {
    let device = burn::tensor::Device::flex();
    let (cos, sin) = rope_tables(4, &device);
    assert_eq!(cos.dims(), [4, HEAD_DIM]);
    let c = cos.into_data().try_to_vec::<f32>().expect("cos");
    let s = sin.into_data().try_to_vec::<f32>().expect("sin");
    // Position 0: cos = 1, sin = 0 everywhere (freq 0 x pos 0).
    for d in 0..HEAD_DIM {
        assert!((c[d] - 1.0).abs() < 1e-6, "cos[0,{d}] = {}", c[d]);
        assert!(s[d].abs() < 1e-6, "sin[0,{d}] = {}", s[d]);
    }
    // Position 1, dimension 0: angle = 1 rad (inv_freq[0] = theta^0 = 1).
    assert!((c[HEAD_DIM] - 1.0f32.cos()).abs() < 1e-6);
    assert!((s[HEAD_DIM] - 1.0f32.sin()).abs() < 1e-6);
    // The duplicated half: dim d and dim d + half carry the SAME angle, which
    // is what makes `cat(freqs, freqs)` a rotation rather than two rotations.
    for d in 0..HEAD_DIM / 2 {
        assert!(
            (c[HEAD_DIM + d] - c[HEAD_DIM + d + HEAD_DIM / 2]).abs() < 1e-6,
            "dim {d} and {} must share an angle",
            d + HEAD_DIM / 2
        );
    }
    // A longer request grows the table.
    let (cos2, _) = rope_tables(64, &device);
    assert_eq!(cos2.dims(), [64, HEAD_DIM]);
}

/// The refusal path: a build without `burn-rt` must name the feature, and a
/// non-graph-scalar pooling must be refused before any load. Both are cheap and
/// neither needs the artifact.
#[test]
fn scorer_refuses_wrong_pooling_by_name() {
    let weight = weights_path();
    let req = LoadRequest {
        weights: &weight,
        model_name: "hs-rerank-1",
        dim: 0,
        pooling: crate::infer::Pooling::Mean,
        graph: crate::infer::GraphInputs {
            position_ids: false,
            zero_multimodal: false,
        },
        output: "logits",
    };
    let err = match open(&req) {
        Ok(_) => panic!("a Mean-pooled model must not load as a pair scorer"),
        Err(e) => format!("{e:#}"),
    };
    assert!(
        err.contains("graph-scalar"),
        "refusal must name what the scorer serves, got: {err}"
    );
}
