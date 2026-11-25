//! Decoder tests for the gemma2 port.
//!
//! In a submodule rather than inline because the file cap bites: the decoder
//! plus its tests was 43 KB. Same access (`super::*`), same gate.

// The parent module includes this file as `mod tests`, so `super` IS the
// decoder. `use super::*` imports its items but not its private `use` lines, so
// the burn types the tests touch are named explicitly here.
use super::*;
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};

fn dev() -> Device {
    Device::flex()
}

/// THE polarity test. Two real tokens padded out to eight must read as
/// `[false, false, true, true, true, true, true, true]` — i.e. the tensor
/// the seam hands over is `true = masked out`.
///
/// A double negation here does not crash and does not produce NaN: it
/// produces a plausible vector with padded positions attending, which is the
/// worst failure shape this crate knows (SPEC §2.5, constraint 6). Cheap
/// test, expensive bug.
#[test]
fn pad_mask_polarity_is_true_equals_masked() {
    let d = dev();
    let seq = 8;
    // Two real tokens, six pads — exactly what `GemmaBurn::pack` builds.
    let mut masked = vec![true; seq];
    masked[0] = false;
    masked[1] = false;
    let mask: Tensor<2, Bool> = Tensor::from_data(TensorData::new(masked, [1, seq]), &d);

    let bits: Vec<bool> = mask
        .clone()
        .into_data()
        .try_to_vec::<bool>()
        .expect("bool round-trip");
    assert_eq!(
        bits,
        vec![false, false, true, true, true, true, true, true],
        "seam contract is true = masked out"
    );

    // The pooling weights must therefore be 1 for the real tokens only.
    // Weights are derived on device from the 2-D mask (the `pad_mask_data`
    // helper this used to call was replaced by `real_token_weights` when the
    // vulkan Bool-dtype assert forced the host round-trip out).
    let w: Vec<f32> = real_token_weights(1, seq, mask.clone())
        .into_data()
        .try_to_vec::<f32>()
        .expect("weight round-trip");
    assert_eq!(w, vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

    // And the band mask must keep real tokens inside the window visible
    // while still masking everything past the window radius.
    let band = build_band_mask(1, seq, mask, &d);
    let b: Vec<bool> = band
        .into_data()
        .try_to_vec::<bool>()
        .expect("bool round-trip");
    assert_eq!(b.len(), seq * seq);
    assert!(!b[0], "q0 -> k0 is inside the window and is a real token");
    assert!(!b[seq + 1], "q1 -> k1 is inside the window");
    assert!(b[2], "k2 is padding, so it must be masked as a key");
}

/// The band is a RADIUS, not a causal or half window: `abs(q - k) <= 512`
/// stays visible, `abs(q - k) > 512` is masked. Checked at the boundary with
/// only the band (no padding), because an off-by-one here silently blinds
/// the model at exactly the chunk length egr indexes most.
#[test]
fn sliding_band_is_a_symmetric_radius() {
    let d = dev();
    let seq = SLIDING_WINDOW + 3;
    // All-real tokens: no padding contribution.
    let mask: Tensor<2, Bool> = Tensor::from_data(TensorData::new(vec![false; seq], [1, seq]), &d);
    let band = build_band_mask(1, seq, mask, &d);
    let b: Vec<bool> = band
        .into_data()
        .try_to_vec::<bool>()
        .expect("bool round-trip");
    let at = |q: usize, k: usize| b[q * seq + k];
    assert!(!at(SLIDING_WINDOW, 0), "exactly 512 apart is INSIDE (<=)");
    assert!(at(SLIDING_WINDOW + 1, 0), "513 apart is outside");
    assert!(!at(0, SLIDING_WINDOW), "the band is symmetric, not causal");
    assert!(at(seq - 1, 0), "far apart must be masked");
}

/// Layer geometry: `(idx + 1) % 6 == 0` is `full_attention` with head_dim
/// 512 / 1 KV head / theta 1e6. The four global layers in a 24-layer stack
/// are 5/11/17/23, exactly as `config.json:layer_types` lists.
#[test]
fn dual_attention_geometry_matches_the_config() {
    let globals: Vec<usize> = (0..NUM_LAYERS).filter(|i| is_global_layer(*i)).collect();
    assert_eq!(globals, vec![5, 11, 17, 23]);
    for i in globals {
        assert_eq!(head_dim_of(i), HEAD_DIM_GLOBAL);
        assert_eq!(kv_heads_of(i), KV_HEADS_GLOBAL);
        assert_eq!(rope_theta_of(i), 1_000_000.0);
    }
    assert_eq!(head_dim_of(0), HEAD_DIM_LOCAL);
    assert_eq!(kv_heads_of(0), KV_HEADS_LOCAL);
    assert_eq!(rope_theta_of(0), 10_000.0);
}

/// The GQA A/B, on the REAL weights: `Expand` and `Grouped` must produce the
/// same pooled embedding for the same batch.
///
/// `Expand` repeats each KV head (`repeat_interleave`) and runs ONE attention
/// call; `Grouped` runs one call per KV head over that head's query block.
/// Same arithmetic, different tiling — so any disagreement is a kernel or
/// shape bug, and it localizes to attention rather than the whole stack.
///
/// `#[ignore]`: needs the 542 MB safetensors (models/embeddinggemma-2).
#[test]
#[ignore = "requires models/embeddinggemma-2/model.safetensors (542 MB)"]
fn gqa_paths_agree_on_real_weights() {
    let spec = crate::models::registry::by_cli_name("gemma").expect("gemma entry");
    let weights = spec
        .weights_for(&spec.dir(), crate::infer::RuntimeKind::Burn)
        .expect("gemma burn weights");
    let d = dev();
    let mut a = Model::load(weights.to_str().expect("utf8"), &d).expect("load gemma");
    a.gqa = GqaMode::Expand;
    let mut b = Model::load(weights.to_str().expect("utf8"), &d).expect("load gemma");
    b.gqa = GqaMode::Grouped;

    // 8 real tokens + 4 pads: exercises both the band mask and the padding
    // path, at a length where the sliding window is fully open.
    let seq = 12;
    let real = 8;
    let ids: Vec<i64> = (0..seq)
        .map(|i| if i < real { 1000 + i as i64 } else { 0 })
        .collect();
    let masked: Vec<bool> = (0..seq).map(|i| i >= real).collect();
    let ids: Tensor<2, Int> = Tensor::from_data(TensorData::new(ids, [1, seq]), &d);
    let mask: Tensor<2, Bool> = Tensor::from_data(TensorData::new(masked, [1, seq]), &d);

    let va: Vec<f32> = a
        .forward(ids.clone(), mask.clone())
        .expect("expand forward")
        .into_data()
        .try_to_vec::<f32>()
        .expect("f32");
    let vb: Vec<f32> = b
        .forward(ids, mask)
        .expect("grouped forward")
        .into_data()
        .try_to_vec::<f32>()
        .expect("f32");

    let cos = crate::infer::numerics::cosine(&va, &vb).expect("comparable");
    let max_abs = va
        .iter()
        .zip(&vb)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[gemma2_rt] GQA A/B at seq {seq} ({real} real): cosine {cos:.7}, \
         max abs diff {max_abs:.3e}"
    );
    assert!(
        cos >= crate::infer::numerics::GATE_MIN_COSINE,
        "grouped GQA and expanded GQA disagree: cosine {cos:.7} at seq {seq} — that means a \
         shape or tiling bug, not a rounding difference (max abs diff {max_abs:.3e})"
    );
}

/// The port against the reference vectors the probe emits, at FULL 768 dims —
/// the port's own correctness gate, independent of the MRL slice.
///
/// ## Reference file contract (fixed shape; nothing reads `ids`)
/// `bench/embeddinggemma-2/burn-port/ref-768.json`:
/// ```json
/// {"texts": ["one text per line", "..."],
///  "embeddings": [[0.01, ... 768 floats ...], "..."]}
/// ```
/// The probe's `embed` mode emits only `{"seq":N,"embeddings":[...]}` — it has
/// no `ids` key, so ids are derived HERE by tokenizing the fixture's own texts
/// with the SAME tokenizer the probe used. A fixture with a bare `ids` array
/// would panic on a file this test treats as present; the texts are the
/// contract instead.
///
/// ## Tokenization, matched to the probe exactly
/// The probe runs `encode(text, true)` — add_special_tokens ON, NO ceremony
/// prefix, NO truncation — and forwards each text at its own natural length,
/// one text per forward, all-false pad mask (it deliberately never pads:
/// "padding would perturb the result via the mask"). This test does the same
/// four things. Deliberately NOT `ceremony::Kind::Gemma` here: the reference has
/// no task/title prefix, so decorating would make the cosine legitimately wrong
/// and send the next reader hunting a phantom decoder bug.
///
/// Absent file is a LOUD skip (the fixture is produced by another lane), never
/// a silent pass.
#[test]
#[ignore = "requires the 542 MB safetensors + bench/embeddinggemma-2/burn-port/ref-768.json"]
fn matches_the_probe_reference_at_768() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bench/embeddinggemma-2/burn-port/ref-768.json");
    if !path.is_file() {
        eprintln!(
            "SKIP: reference vectors not present at {} — generate them with the probe \
             (`gemma-burn-probe-vulkan embed --device vulkan <out.json>`) to hard-gate the port. \
             The file's `texts` array must be the exact strings that produced `embeddings`.",
            path.display()
        );
        return;
    }
    let raw = std::fs::read_to_string(&path).expect("read reference");
    let doc = crate::proto::parse(&raw).expect("parse reference");
    let arr = |k: &str| -> Vec<crate::proto::Value> {
        doc.as_obj()
            .and_then(|o| o.iter().find(|(n, _)| n == k).map(|(_, v)| v))
            .and_then(|v| v.as_arr())
            .unwrap_or_else(|| panic!("reference has no array `{k}`"))
            .to_vec()
    };
    let rows = arr("embeddings");
    let texts: Vec<String> = arr("texts")
        .iter()
        .map(|v| v.as_str().expect("reference text").to_string())
        .collect();
    assert_eq!(
        rows.len(),
        texts.len(),
        "reference must carry one text per embedding — the ids are derived from these texts"
    );
    assert!(
        rows.len() >= 5,
        "the gate wants at least 5 varied texts, not a two-point toy"
    );

    // Same TOKENIZER as the shipped gemma path. No ceremony on either side: the
    // probe's `embed` mode tokenizes each stdin line verbatim, so the fixture's
    // `texts` are exactly the lines that were piped in, and this test tokenizes
    // those same strings verbatim. Decorating here (or there) would make the
    // two sides tokenize different strings and drift every cosine for a reason
    // that has nothing to do with the port.
    let spec = crate::models::registry::by_cli_name("gemma").expect("gemma entry");
    let tok_path = spec.tokenizer_path(&spec.dir());
    let tok = tokenizers::Tokenizer::from_file(&tok_path)
        .unwrap_or_else(|e| panic!("load {}: {e}", tok_path.display()));
    let weights = spec
        .weights_for(&spec.dir(), crate::infer::RuntimeKind::Burn)
        .expect("gemma burn weights");
    let d = dev();
    let model = Model::load(weights.to_str().expect("utf8"), &d).expect("load gemma");

    let mut worst = (0usize, f32::INFINITY);
    for (i, cell) in rows.iter().enumerate() {
        let want: Vec<f32> = cell
            .as_arr()
            .expect("reference row")
            .iter()
            .map(|v| v.as_f64().expect("number") as f32)
            .collect();
        let enc = tok
            .encode(texts[i].as_str(), true)
            .unwrap_or_else(|e| panic!("tokenize reference text {i}: {e}"));
        let row_ids: Vec<i64> = enc.get_ids().iter().map(|id| *id as i64).collect();
        let n = row_ids.len();
        assert!(n > 0, "reference text {i} tokenized to nothing");
        let ids: Tensor<2, Int> = Tensor::from_data(TensorData::new(row_ids, [1, n]), &d);
        // The probe embeds each text in its own forward with no padding, so the
        // mask is all-real (all `false` in this port's true=masked polarity).
        let mask: Tensor<2, Bool> = Tensor::from_data(TensorData::new(vec![false; n], [1, n]), &d);
        let got: Vec<f32> = model
            .forward(ids, mask)
            .expect("forward")
            .into_data()
            .try_to_vec::<f32>()
            .expect("f32");
        assert_eq!(
            got.len(),
            want.len(),
            "row {i}: dim mismatch — the reference must be FULL 768 wide, not MRL-sliced"
        );
        let c = crate::infer::numerics::cosine(&want, &got).expect("comparable");
        if c < worst.1 {
            worst = (i, c);
        }
    }
    let gate = crate::infer::numerics::GATE_MIN_COSINE;
    assert!(
        worst.1 >= gate,
        "gemma2 port vs probe reference: min cosine {:.7} at text {} < {gate:.4}. Bisect with \
         `Model::forward_tap` (layer indices + TAP_FINAL), not by guessing.",
        worst.1,
        worst.0
    );
    eprintln!(
        "gemma2 port vs probe reference (768): min cosine {:.7} over {} texts",
        worst.1,
        rows.len()
    );
}
