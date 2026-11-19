// Numerics gate: the Rust loader must reproduce the python-verified walk.
//
// Run with `cargo test --release locator_numerics -- --nocapture`. Prints the
// comparison so the numbers can be quoted in the bench report.
//
// The reference values are produced by `bench/locator-rust/ref.py` from the
// SAME artifact with the SAME semantics (drop UNK, (q-126)*scale, norm+1e-32),
// and the gate is cosine >= 0.999999 — the `--check-burn vs-ref` shape.

use super::{MaxSimTable, TABLE_DIM, UNK_ID};

fn potion_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/potion")
}

fn table() -> Option<MaxSimTable> {
    let p = potion_dir().join("model_int8.onnx");
    if !p.is_file() {
        eprintln!("skipping numerics gate: {} absent", p.display());
        return None;
    }
    Some(MaxSimTable::open(&p).expect("loader must open the shipped artifact"))
}

#[test]
fn locator_table_shape_and_constants() {
    let Some(t) = table() else { return };
    // 63_457 x 256 u8 is the whole table; if the artifact changed shape the
    // loader refuses, so reaching here is itself the assertion.
    assert_eq!(t.resident_bytes(), 63_457 * 256);
}

/// 100 deterministic rows must match the reference to within f32 round-trip.
#[test]
fn locator_dequant_matches_reference_rows() {
    let Some(t) = table() else { return };
    let ref_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/locator-rust/ref_rows.tsv");
    if !ref_path.is_file() {
        eprintln!("skipping row gate: {} absent", ref_path.display());
        return;
    }
    let text = std::fs::read_to_string(&ref_path).expect("read ref_rows.tsv");
    let mut worst = 0f32;
    let mut n = 0usize;
    for line in text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split('\t');
        let id: u32 = it.next().unwrap().parse().unwrap();
        let want: Vec<f32> = it
            .next()
            .unwrap()
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(want.len(), TABLE_DIM, "reference row width");
        // SAFETY: row_into reads within TABLE_ROWS*TABLE_DIM for any id below
        // TABLE_ROWS; the fixture only carries such ids.
        let mut got = [0f32; TABLE_DIM];
        t.row_into_for_test(id, &mut got);
        for (a, b) in got.iter().zip(want.iter()) {
            worst = worst.max((a - b).abs());
        }
        n += 1;
    }
    eprintln!("rows={n} max_abs_diff={worst:.9}");
    assert!(n >= 100, "expected >=100 reference rows, got {n}");
    assert!(worst < 1e-5, "dequant drift {worst} exceeds 1e-5");
}

/// 10 real chunk window scores must match the reference within cosine 0.999999.
///
/// Scores are compared as vectors (not element-wise) because that is the gate
/// the brief set, and a uniform scale error inside the table would shift every
/// score together while preserving order — exactly the failure a per-element
/// epsilon misses and a cosine catches.
#[test]
fn locator_window_scores_match_reference() {
    let Some(t) = table() else { return };
    let ref_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/locator-rust/ref_scores.tsv");
    if !ref_path.is_file() {
        eprintln!("skipping score gate: {} absent", ref_path.display());
        return;
    }
    let tok_path = potion_dir().join("tok_onnx.json");
    let mut tok = tokenizers::Tokenizer::from_file(&tok_path).expect("locator tokenizer");
    tok.with_truncation(None).expect("clear truncation");

    let text = std::fs::read_to_string(&ref_path).expect("read ref_scores.tsv");
    let mut got_all = Vec::new();
    let mut want_all = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        // query \t body-on-one-line \t score
        let mut it = line.splitn(3, '\t');
        let q = it.next().unwrap();
        let body = it.next().unwrap();
        let want: f32 = it.next().unwrap().parse().unwrap();
        let q_ids = MaxSimTable::encode_kept(&tok, q).unwrap();
        let d_ids = MaxSimTable::encode_kept(&tok, body).unwrap();
        got_all.push(t.best_window(&q_ids, &d_ids));
        want_all.push(want);
    }
    assert!(got_all.len() >= 10, "expected >=10 reference scores");
    let cos = cosine(&got_all, &want_all);
    let worst = got_all
        .iter()
        .zip(&want_all)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "scores n={} cosine={cos:.9} max_abs_diff={worst:.9}",
        got_all.len()
    );
    assert!(cos >= 0.999999, "cosine {cos} below the 0.999999 gate");
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    for (x, y) in a.iter().zip(b) {
        dot += f64::from(*x) * f64::from(*y);
        na += f64::from(*x) * f64::from(*x);
        nb += f64::from(*y) * f64::from(*y);
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-32)
}

/// The 512-token trap, asserted rather than assumed: the shipped tokenizer must
/// NOT cap, and UNK must be dropped.
#[test]
fn locator_tokenizer_is_untruncated_and_drops_unk() {
    let tok_path = potion_dir().join("tok_onnx.json");
    if !tok_path.is_file() {
        return;
    }
    let mut tok = tokenizers::Tokenizer::from_file(&tok_path).expect("tokenizer");
    tok.with_truncation(None).expect("clear truncation");
    // 700 repetitions of a real word: well past 512 tokens if the cap leaked.
    let long = "error ".repeat(700);
    let ids = MaxSimTable::encode_kept(&tok, &long).unwrap();
    assert!(
        ids.len() > 512,
        "tokenizer capped at {} tokens — the 512 trap is active",
        ids.len()
    );
    assert!(
        ids.iter().all(|&i| i != UNK_ID),
        "UNK tokens must be dropped"
    );
}
