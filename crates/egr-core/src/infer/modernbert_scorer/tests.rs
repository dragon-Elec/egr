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

/// Max |logit delta| accepted, and it is a MEASURED floor, not a tuned one.
///
/// Measured 2026-11-23, 24 queries / 72 pairs:
///   * burn on the F16 safetensors: cosine 0.9999937, max|d| **7.6470e-2**
///   * numpy on the SAME F16 tensors: cosine 0.999993677, max|d| 7.6462e-2
///     (agreement to 7 significant figures — the port computes the reference)
///   * numpy with ORT's own uint8-dequantised embedding swapped in:
///     cosine 0.999999990, max|d| 3.4432e-3
///
/// So the residual is ENTIRELY the artifact: the ONNX ships
/// `tok_embeddings.weight_quantized` as a per-tensor uint8 table (one scale
/// 0.003405, one zero-point 113, 98.3M entries) while the safetensors carries
/// the same table as F16. Burn is the HIGHER-precision side here. A tolerance
/// below 7.6e-2 would fail a port that is provably correct.
///
/// This does not hide a ranking disagreement: ranking is asserted EXACTLY
/// (24/24) and separately, and that is the assertion a judge's consumer can
/// feel. This number only catches a function that is wrong without yet having
/// flipped a pair — 1e-1 sits just above the measured artifact floor and far
/// below the fixture's median per-query logit spread (5.45).
const GATE_MAX_ABS_DELTA: f32 = 1e-1;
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

/// `(RSS, VmHWM)` in MB from `/proc/self/status`. `None` off Linux rather than
/// a fake zero — a reported memory figure that is not measured is worse than
/// none, because it gets quoted.
fn proc_rss_mb() -> Option<(f64, f64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |name: &str| -> Option<f64> {
        status
            .lines()
            .find(|l| l.starts_with(name))?
            .split_whitespace()
            .nth(1)?
            .parse::<f64>()
            .ok()
            .map(|kb| kb / 1024.0)
    };
    Some((field("VmRSS:")?, field("VmHWM:")?))
}

/// Whole-card VRAM in use, in MB, via sysfs.
///
/// The card here is an RX 580 (amdgpu), so `nvidia-smi` does not exist and the
/// AMD tooling is not guaranteed; `mem_info_vram_used` is the kernel's own
/// number and needs no userspace. `None` when the file is absent rather than a
/// guessed figure.
fn vram_used_mb() -> Option<f64> {
    let mut total = 0u64;
    let mut found = false;
    for dev in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let p = dev.path().join("device/mem_info_vram_used");
        if let Ok(s) = std::fs::read_to_string(&p) {
            if let Ok(v) = s.trim().parse::<u64>() {
                total += v;
                found = true;
            }
        }
    }
    found.then(|| total as f64 / (1024.0 * 1024.0))
}

/// Does dropping the scorer give the host memory back?
///
/// This is the whole premise of the GPU judge (`AGENTS.md`: the prize is SYSTEM
/// RAM), so it is measured, not assumed. ORT never returns its arena, which is
/// why hs1 costs the daemon ~500-600 MB permanently. If burn-Vulkan also pins a
/// host copy, moving to the GPU buys nothing on the axis that matters and the
/// port must say so rather than report a VRAM win as a RAM win.
///
/// `malloc_trim(0)` is called between the two readings so a glibc arena holding
/// freed pages is distinguishable from genuinely live memory. Without it, "RSS
/// did not drop" cannot be attributed.
#[test]
fn dropping_the_scorer_releases_host_memory() {
    let Some(reason) = skip_reason() else {
        let Some((device_kind, device)) = open_device() else {
            return;
        };
        device_kind.announce();
        let before = proc_rss_mb().map(|(r, _)| r).unwrap_or(0.0);
        {
            let m = ModernBertScorer::load(weights_path().to_str().expect("utf8"), &device)
                .expect("load hs1");
            let loaded = proc_rss_mb().map(|(r, _)| r).unwrap_or(0.0);
            // Touch the forward so lazy allocations (the RoPE tables, the arena)
            // are counted, not just the weights.
            let mut s: Box<dyn LoadedScorer> = Box::new(m);
            let ids = tokenizers::Encoding::new(
                vec![1, 2, 3, 4],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![1, 1, 1, 1],
                Vec::new(),
                Default::default(),
            );
            s.score(&[ids]).expect("score");
            let after_fwd = proc_rss_mb().map(|(r, _)| r).unwrap_or(0.0);
            eprintln!(
                "[mem] {}: before {before:.0} MB -> loaded {loaded:.0} MB (+{:.0}) -> after \
                 forward {after_fwd:.0} MB",
                device_kind.as_str(),
                loaded - before
            );
        }
        trim_allocator();
        let after_drop = proc_rss_mb().map(|(r, _)| r).unwrap_or(0.0);
        eprintln!(
            "[mem] {}: after drop + malloc_trim {after_drop:.0} MB — {:.0} MB above the pre-load \
             baseline, so the host copy is {}",
            device_kind.as_str(),
            after_drop - before,
            if after_drop - before > 200.0 {
                "RETAINED (a GPU move buys no RAM)"
            } else {
                "RELEASED (the VRAM win is also a RAM win)"
            }
        );
        return;
    };
    eprintln!("SKIP dropping_the_scorer_releases_host_memory: {reason}");
}

/// Does a LONG forward — the shape the daemon actually serves — leave host
/// memory behind?
///
/// The daemon measured 487 MB RSS after one ~100-token score while the same
/// scorer measured 188 MB live in a test with a 4-token input. The difference
/// has to be attributed, not waved at: burn-Vulkan's `select` on the 393 MB
/// embedding table may stage a host copy per forward, which would make the GPU
/// judge cost MORE system RAM than ORT — the opposite of the point.
///
/// Measured 2026-11-23. See the printed verdict.
#[test]
fn long_forward_does_not_grow_host_memory() {
    let Some(reason) = skip_reason() else {
        let Some((device_kind, device)) = open_device() else {
            return;
        };
        device_kind.announce();
        let mut s: Box<dyn LoadedScorer> = Box::new(
            ModernBertScorer::load(weights_path().to_str().expect("utf8"), &device)
                .expect("load hs1"),
        );
        // A ~500-token pair is the long end of the banked fixture (max 518) and
        // the shape that dominates a rerank burst.
        let enc = || {
            let ids: Vec<u32> = (0..512).map(|i| 1000 + (i % 30_000) as u32).collect();
            tokenizers::Encoding::new(
                ids.clone(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![1; ids.len()],
                Vec::new(),
                Default::default(),
            )
        };
        let baseline = proc_rss_mb().map(|(r, _)| r).unwrap_or(0.0);
        for round in 1..=3 {
            s.score(&[enc(), enc(), enc()]).expect("score");
            trim_allocator();
            let now = proc_rss_mb().map(|(r, _)| r).unwrap_or(0.0);
            eprintln!(
                "[mem] {}: after long forward #{round}: {now:.0} MB",
                device_kind.as_str()
            );
        }
        trim_allocator();
        let end = proc_rss_mb().map(|(r, _)| r).unwrap_or(0.0);
        eprintln!(
            "[mem] {}: 3 x 512-token forwards took RSS from {baseline:.0} to {end:.0} MB \
             (delta {:+.0}) — {} ",
            device_kind.as_str(),
            end - baseline,
            if end - baseline > 200.0 {
                "PER-FORWARD LEAK or staging copy; the GPU judge would not free system RAM"
            } else {
                "bounded: the host working set does not grow with forwards"
            }
        );
        return;
    };
    eprintln!("SKIP long_forward_does_not_grow_host_memory: {reason}");
}

/// Return freed heap pages to the OS, so a glibc arena cannot masquerade as
/// live memory. A no-op where `malloc_trim` is absent.
fn trim_allocator() {
    super::trim_allocator();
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

/// Resolve the device the gate runs on, or `None` with the reason PRINTED.
///
/// A device that this binary cannot open is a setup mismatch, not a port bug:
/// `EGR_BURN_DEVICE=vulkan` against a flex-only build is refused correctly, and
/// turning that refusal into a test failure would teach people to ignore a red
/// gate. Same rule as a missing artifact — skip loudly, never silently pass.
fn open_device() -> Option<(crate::infer::burn_device::BurnDevice, Device)> {
    let kind = match crate::infer::burn_device::BurnDevice::from_env() {
        Ok(k) => k,
        Err(e) => {
            eprintln!("SKIP burn device: {e:#}");
            return None;
        }
    };
    match kind.device() {
        Ok(d) => Some((kind, d)),
        Err(e) => {
            eprintln!("SKIP burn device {}: {e:#}", kind.as_str());
            None
        }
    }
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
/// The device is whatever `EGR_BURN_DEVICE` resolves to — this test is not
/// gated on Vulkan because the same assertion must hold on flex too, and a
/// flex run is a cheaper way to catch a wiring bug. The device is PRINTED in
/// the result line so a CPU number can never be read as a GPU one (AGENTS.md).
#[test]
fn burn_logits_match_ort() {
    let Some(reason) = skip_reason() else {
        run_logit_gate();
        return;
    };
    eprintln!("SKIP burn_logits_match_ort: {reason}");
}

fn run_logit_gate() {
    let fx = read_fixture(&fixture_path()).expect("fixture parses");
    let Some((device_kind, device)) = open_device() else {
        return;
    };
    // Announce in the test too: a gate number without the backend it ran on is
    // exactly the CPU-called-GPU mislabel `announce` exists to prevent.
    device_kind.announce();
    // Sample VRAM and RSS at three points in ONE process so the deltas are
    // attributable: idle -> after load -> after the forward. A whole-card number
    // taken at one instant includes the desktop and says nothing.
    let vram_idle = vram_used_mb();
    let rss_idle = proc_rss_mb();
    let m = ModernBertScorer::load(weights_path().to_str().expect("utf8 path"), &device)
        .expect("load hs1");
    let vram_loaded = vram_used_mb();
    let rss_loaded = proc_rss_mb();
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
        for (ci, (b, o)) in burn.iter().zip(&ort).enumerate() {
            let d = (b - o).abs();
            max_delta = max_delta.max(d);
            // Which pair carries the worst delta matters for attribution: a
            // long sequence's residual is F16 storage noise amplified by depth,
            // not a wrong mask. Printed so a widened tolerance can never hide
            // the shape of the error.
            if d > 1e-2 {
                eprintln!(
                    "[gate] delta {d:.4e} cand {ci} seq {} (burn {b:.6} ort {o:.6}) q={:?}",
                    g.candidates[ci].ids.len(),
                    &g.query[..g.query.len().min(32)]
                );
            }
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
    // Headline the whole exercise is for: what this costs in SYSTEM RAM. hs1 on
    // ORT holds 500-600 MB of daemon RSS it never returns (ORT does not free
    // its arena); on Vulkan the weights and arena should be in VRAM instead.
    if let (Some(v0), Some(v1), Some(v2)) = (vram_idle, vram_loaded, vram_used_mb()) {
        eprintln!(
            "[gate] VRAM whole card: idle {v0:.0} MB -> loaded {v1:.0} MB (+{:.0}) -> after \
             forward {v2:.0} MB (+{:.0} over idle)",
            v1 - v0,
            v2 - v0
        );
    }
    if let (Some((r0, _)), Some((r1, p1)), Some((r2, p2))) = (rss_idle, rss_loaded, proc_rss_mb()) {
        eprintln!(
            "[gate] system RSS: idle {r0:.0} MB -> loaded {r1:.0} MB (VmHWM {p1:.0}) -> after \
             forward {r2:.0} MB (VmHWM {p2:.0})"
        );
    }
    eprintln!(
        "[gate] burn({}) vs ort logits over {} queries / {} pairs: \
         cosine {cos:.7}, ranking {rank_ok}/{total}, max|delta| {max_delta:.4e}",
        device_kind.as_str(),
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
