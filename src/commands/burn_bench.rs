//! `--check-burn gemma-bench`: the throughput/shape probe for the gemma burn arm.
//!
//! Split into its own file because `check_burn.rs` is at 29 KB and this is a
//! different concern: `check_burn` answers "are the numbers right", this answers
//! "how fast is this build, and did the build I am comparing against produce the
//! SAME numbers".
//!
//! ## Why a whole mode rather than a test
//! The null test for kernel fusion needs TWO BINARIES of the same commit — burn
//! 0.22 has no runtime fusion toggle (fusion is compile-time: `burn-wgpu`'s
//! `fusion` feature swaps the backend type for `burn_fusion::Fusion<CubeBackend>`
//! in `burn-wgpu/src/lib.rs:56`). So the comparison is one process per build,
//! each emitting timing AND the output vectors for the same input. Comparing two
//! in-process runs of the same binary would prove nothing about the feature.
//!
//! ## What it must report, and why each number is there
//!   * `tok_s` — the headline. Dispatch-bound work is where fusion should show.
//!   * `ms` per shape, because a single aggregate hides a shape regression.
//!   * `vm_hwm_mb` — the resident floor; AGENTS.md's OOM rule needs the number
//!     rather than an assumption.
//!   * `device` — a "GPU" number from a flex build is the exact mislabel this
//!     mode exists to prevent (ADR-001 §6).
//!   * vectors (when `EGR_BENCH_DUMP` is set) — so the OTHER build's vectors can
//!     be compared at cosine >= 0.999. Fusion must change launch count, never
//!     arithmetic.

#[cfg(feature = "burn-rt")]
use anyhow::{Context, Result};

/// Default shapes the benchmark runs when `EGR_BENCH_SHAPES` is unset. 32x160 is
/// the shape egr actually issues for a quick query batch; 32x700 is an indexing
/// batch; 8x700 a small one.
#[cfg(feature = "burn-rt")]
const SHAPES: &[(usize, usize)] = &[(32, 160), (32, 700), (8, 700)];

/// Shape list override: `EGR_BENCH_SHAPES="28:160,64:160,128:160"`.
///
/// Rule #3141: a value that will be swept starts as a knob. The batch sweep
/// (does throughput scale with rows at fixed seq, i.e. is the card
/// dispatch-bound or compute-bound?) cannot be run against a const without a
/// rebuild per value, and 32x160 is egr's quick shape while 28x160 is quick's
/// TRUE slice count — neither can be reached by editing a const for every
/// trial. Invalid entries are refused rather than silently skipped: a typo in
/// a sweep list must not read as a shape that produced no row.
#[cfg(feature = "burn-rt")]
fn bench_shapes() -> Result<Vec<(usize, usize)>> {
    let Ok(raw) = std::env::var("EGR_BENCH_SHAPES") else {
        return Ok(SHAPES.to_vec());
    };
    let mut out = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (r, s) = part.split_once(':').ok_or_else(|| {
            anyhow::anyhow!(
                "EGR_BENCH_SHAPES entry {part:?} is not rows:seq — use e.g. 28:160,64:160"
            )
        })?;
        let rows: usize = r.trim().parse().map_err(|_| {
            anyhow::anyhow!("EGR_BENCH_SHAPES entry {part:?}: {r:?} is not a row count")
        })?;
        let seq: usize = s.trim().parse().map_err(|_| {
            anyhow::anyhow!("EGR_BENCH_SHAPES entry {part:?}: {s:?} is not a sequence length")
        })?;
        anyhow::ensure!(
            rows > 0 && rows <= 4096 && seq > 0 && seq <= 32768,
            "EGR_BENCH_SHAPES entry {part:?}: rows must be 1..=4096 and seq 1..=32768"
        );
        out.push((rows, seq));
    }
    anyhow::ensure!(
        !out.is_empty(),
        "EGR_BENCH_SHAPES set but produced no shapes"
    );
    Ok(out)
}

#[cfg(feature = "burn-rt")]
pub(crate) fn gemma_bench(json: bool) -> Result<()> {
    use crate::infer::RuntimeKind;

    let spec = crate::models::registry::by_cli_name("gemma").expect("the registry carries gemma");
    let dir = spec.dir();
    anyhow::ensure!(
        dir.join("model.safetensors").is_file(),
        "gemma burn weights missing at {} — see models/embeddinggemma-2/SHA256SUMS",
        dir.join("model.safetensors").display()
    );

    let device_name = std::env::var("EGR_BURN_DEVICE").unwrap_or_else(|_| "flex".to_string());
    let t_load = std::time::Instant::now();
    let (mut model, timings) = crate::infer::open_model(spec, RuntimeKind::Burn)
        .with_context(|| format!("open gemma through burn on device {device_name:?}"))?;
    let load_ms = t_load.elapsed().as_millis();

    // Per-shape warmup (sentinel order 2026-11-17): each (rows,seq) is a
    // DIFFERENT kernel/autotune set on CubeCL, so a single global warmup lets the
    // first measured shape absorb autotune for its own shape — the 2026-11-17
    // fused arm measured 18,210 ms at 32x160 from exactly that bleed while the
    // same binary did 1,515 tok/s at 32x700. Each shape now runs ONE discarded
    // forward first (reported as warm_ms) and the timed run after it is
    // steady-state. 32x160 is egr's quick-mode shape — the row the product
    // actually reads — so it must not carry another shape's or its own
    // compile cost.
    let shapes = bench_shapes()?;
    let mut results = Vec::with_capacity(shapes.len());
    let mut dump: Vec<String> = Vec::new();
    for &(rows, seq) in &shapes {
        let texts = fixed_texts(rows, seq);
        let warm = std::time::Instant::now();
        let _ = model.embed_batch(&texts)?;
        let warm_ms = warm.elapsed().as_millis();
        // One repeated run: `embed_batch` already batches internally, and a mean
        // over repeats would hide variance behind a float nobody can re-derive.
        let t = std::time::Instant::now();
        let vectors = model.embed_batch(&texts)?;
        let ms = t.elapsed().as_millis().max(1);
        anyhow::ensure!(
            vectors.len() == rows && vectors.iter().all(|v| v.len() == spec.dim as usize),
            "shape {rows}x{seq}: got {} vectors of {:?} dims, expected {rows} x {}",
            vectors.len(),
            vectors.first().map(|v| v.len()),
            spec.dim
        );
        let tokens = (rows * seq) as f64;
        let tok_s = tokens / (ms as f64 / 1000.0);
        results.push((rows, seq, warm_ms, ms, tok_s));
        // The FIRST vector of the FIRST shape is the comparison anchor: it is
        // deterministic (same ids in both builds) and 256 floats of payload.
        if rows == shapes[0].0 && seq == shapes[0].1 {
            dump = vectors[0].iter().map(|x| format!("{x:.9}")).collect();
        }
    }

    let hwm = super::check_burn::check_burn_hwm_mb();
    if let Some(path) = std::env::var_os("EGR_BENCH_DUMP") {
        let path = std::path::Path::new(&path);
        std::fs::write(
            path,
            format!(
                "{{\"device\":{},\"shape\":[{},{}],\"vector\":[{}]}}",
                crate::commands::json_str(&device_name),
                shapes[0].0,
                shapes[0].1,
                dump.join(",")
            ),
        )
        .with_context(|| format!("write bench dump {}", path.display()))?;
        eprintln!("gemma-bench: wrote anchor vector to {}", path.display());
    }

    if json {
        let shape_rows: Vec<String> = results
            .iter()
            .map(|(r, s, warm_ms, ms, tok)| {
                format!("{{\"rows\":{r},\"seq\":{s},\"warm_ms\":{warm_ms},\"ms\":{ms},\"tok_s\":{tok:.1}}}")
            })
            .collect();
        println!(
            "{{\"mode\":\"gemma-bench\",\"model\":{},\"device\":{},\"load_ms\":{load_ms},\"session_load_ms\":{},\"tokenizer_load_ms\":{},\"shapes\":[{}],\"vm_hwm_mb\":{hwm}}}",
            crate::commands::json_str(spec.name),
            crate::commands::json_str(&device_name),
            timings.session_load_ms,
            timings.tokenizer_load_ms,
            shape_rows.join(",")
        );
    } else {
        println!(
            "gemma-bench: {} on burn device {device_name} (load {load_ms} ms; per-shape warmup is in each row)",
            spec.name
        );
        for (rows, seq, warm_ms, ms, tok) in &results {
            println!("  {rows}x{seq}: warmup {warm_ms} ms, then {ms} ms = {tok:.1} tok/s");
        }
        println!("  VmHWM {hwm} MB");
    }
    Ok(())
}

/// `rows` copies of one text of roughly `seq` whitespace-separated words.
///
/// Ids, not characters, are what the shapes are really about; a word-per-token
/// approximation is enough to land near `seq` tokens and is identical in both
/// builds, which is what the comparison needs.
#[cfg(feature = "burn-rt")]
fn fixed_texts(rows: usize, seq: usize) -> Vec<String> {
    let body = "token ".repeat(seq);
    let text = format!("title: bench | text: {body}");
    let _ = rows;
    vec![text; rows]
}
