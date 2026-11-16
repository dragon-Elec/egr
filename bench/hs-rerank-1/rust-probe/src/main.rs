//! hs1 Rust-path probe: load-time + RSS + latency for the hs-rerank-1 ONNX
//! reranker, contrasting the SINGLE-FILE model against the EXTERNAL-DATA split.
//!
//! This is NOT egr integration. It is the measurement the hs1 adoption decision
//! was gated on (memory #3145: a model's RAM cost must be measured in the
//! shipped Rust path, not a Python probe). It replicates the shipped session
//! policy and the shipped rerank shape so the numbers transfer:
//!
//!   * ORT session: Level3, intra = half cores capped 8 (egr/embedder.rs,
//!     f2llm.rs, quick/potion.rs all share this policy), inter = 1.
//!   * Shape: ONE query x 28 candidate pairs, 110-word slices tokenized as
//!     cross-encoder pairs, sub-batched by egr's attention budget
//!     (rows x max_len^2 <= 1e6) — egr/quick's rerank unit.
//!   * ONE model session per process (OOM discipline). Run this binary once
//!     per variant; it never holds two sessions at once.
//!
//! Three variants, so the mmap claim is ATTRIBUTED, not assumed:
//!   single — the original 160,582,339 B file, all 56 initializers embedded.
//!            ORT materialises every initializer into the session -> private
//!            anonymous memory (the malloc side).
//!   split  — model.onnx + model.onnx.data; ORT resolves external data from
//!            the file, mmap'ing the .onnx_data blob (file-backed, evictable,
//!            shared across processes via page cache).
//!   inmem  — the SAME split bytes, but the .data blob is slurped into an
//!            anonymous Vec and handed to the session in-memory
//!            (with_external_initializer_file_in_memory). Same weights as
//!            `split`, forced OFF the mmap path. If split < inmem, the win is
//!            the mmap path specifically, not merely "smaller graph file".
//!
//! Memory is read from /proc/self/status (VmRSS + VmHWM + RssAnon/RssFile) so
//! the numbers are the kernel's, not ORT's self-report.
//!
//! Usage:
//!   hs1-rust-probe <single|split|inmem> <model.onnx> <batch28.txt> <tokenizer.json>

use std::time::Instant;

use anyhow::{Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

/// EGR_ATTENTION_UNITS default (src/embedder.rs env_attention_units):
/// rows x max_len^2 <= 1e6. The 28-pair call is sub-batched by this.
const ATTENTION_UNITS: usize = 1_000_000;

/// Shipped session policy: half the cores, capped at 8 (egr embedder/f2llm).
fn shipped_threads() -> usize {
    let n = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    n.div_ceil(2).clamp(1, 8)
}

/// (VmRSS, VmHWM) in MB from /proc/self/status.
fn rss_mb() -> (f64, f64) {
    let s = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let mut rss = 0.0;
    let mut hwm = 0.0;
    for line in s.lines() {
        if let Some(v) = line.strip_prefix("VmRSS:") {
            rss = v.split_whitespace().next().unwrap().parse::<f64>().unwrap() / 1024.0;
        } else if let Some(v) = line.strip_prefix("VmHWM:") {
            hwm = v.split_whitespace().next().unwrap().parse::<f64>().unwrap() / 1024.0;
        }
    }
    (rss, hwm)
}

/// (RssAnon, RssFile) in MB from /proc/self/status. RssAnon = malloc'd heap
/// (the single-file weights); RssFile = file-backed resident pages (the mmap'd
/// external-data blob + the .so). The split lever shows up as a fall in
/// RssAnon, which is what is *not* shared across processes.
fn anon_file_mb() -> (f64, f64) {
    let s = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let mut anon = 0.0;
    let mut file = 0.0;
    for line in s.lines() {
        if let Some(v) = line.strip_prefix("RssAnon:") {
            anon = v.split_whitespace().next().unwrap().parse::<f64>().unwrap() / 1024.0;
        } else if let Some(v) = line.strip_prefix("RssFile:") {
            file = v.split_whitespace().next().unwrap().parse::<f64>().unwrap() / 1024.0;
        }
    }
    (anon, file)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(
        args.len() == 5,
        "usage: {} <single|split|inmem> <model.onnx> <batch28.txt> <tokenizer.json>",
        args[0]
    );
    let variant = args[1].as_str();
    let model = &args[2];
    let batch_path = &args[3];
    let tok_path = &args[4];
    let label = variant.to_uppercase();

    let (rss_before, hwm_before) = rss_mb();
    eprintln!("[{label}] rss_before={rss_before:.1}MB hwm_before={hwm_before:.1}MB");

    // ---- load: graph + session ----
    // ort's Error is not Send+Sync, so anyhow::Context does not apply; mirror
    // egr's `.map_err(|e| anyhow::anyhow!(...))` idiom (embedder.rs:254).
    let t_load = Instant::now();
    let env = ort::init()
        .build()
        .map_err(|e| anyhow::anyhow!("ort env: {e}"))?;
    let threads = shipped_threads();

    let mut session = match variant {
        "single" | "split" => {
            let mut sb = Session::builder(&env)
                .map_err(|e| anyhow::anyhow!("session builder: {e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow::anyhow!("opt level: {e}"))?
                .with_intra_threads(threads)
                .map_err(|e| anyhow::anyhow!("intra threads: {e}"))?
                .with_inter_threads(1)
                .map_err(|e| anyhow::anyhow!("inter threads: {e}"))?;
            sb.commit_from_file(model)
                .map_err(|e| anyhow::anyhow!("load {model}: {e}"))?
        }
        "inmem" => {
            // Same bytes as `split`, forced off the mmap path: slurp the .data
            // blob into an anonymous Vec and hand it to the session in-memory.
            let blob = format!("{model}.data");
            let data = std::fs::read(&blob).with_context(|| format!("read {blob}"))?;
            let mut sb = Session::builder(&env)
                .map_err(|e| anyhow::anyhow!("session builder: {e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow::anyhow!("opt level: {e}"))?
                .with_intra_threads(threads)
                .map_err(|e| anyhow::anyhow!("intra threads: {e}"))?
                .with_inter_threads(1)
                .map_err(|e| anyhow::anyhow!("inter threads: {e}"))?
                .with_external_initializer_file_in_memory(
                    "model.onnx.data",
                    std::sync::Arc::from(data),
                )
                .map_err(|e| anyhow::anyhow!("external initializer in memory: {e}"))?;
            sb.commit_from_file(model)
                .map_err(|e| anyhow::anyhow!("load {model} (inmem): {e}"))?
        }
        other => anyhow::bail!("unknown variant {other}"),
    };
    let load_ms = t_load.elapsed().as_millis();

    let tokenizer =
        Tokenizer::from_file(tok_path).map_err(|e| anyhow::anyhow!("tokenizer {tok_path}: {e}"))?;
    let load_total_ms = t_load.elapsed().as_millis();

    let (rss_after_load, hwm_after_load) = rss_mb();
    let (anon_after_load, file_after_load) = anon_file_mb();
    // Definitive mechanism check: is the external-data blob left as a shared
    // file-backed mapping (mmap) or read into anon heap? Print every mapping
    // that names the model file.
    if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
        let base = std::path::Path::new(model)
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        for line in maps.lines() {
            if line.contains(&base) {
                eprintln!("[{label}] MAP {line}");
            }
        }
    }

    // ---- shape: one query x 28 candidate docs, 110-word slices, and egr's
    //      length-sorted attention-budget sub-batching (f2llm.rs:365-410,
    //      embedder.rs:453-490; the python gate's run_hsrank.py sub_batches()).
    //      The 28 pairs do NOT fit one batch: padded to max_len the naive
    //      single batch is 28x802^2 = 18M units, 18x over budget, and inflates
    //      both latency and peak RSS. The shipped shape is the sub-batched one.
    let text = std::fs::read_to_string(batch_path).context("read batch")?;
    let mut lines = text.lines();
    let query = lines
        .next()
        .context("batch needs a query on line 0")?
        .to_string();
    let docs: Vec<String> = lines.map(|s| s.to_string()).collect();
    anyhow::ensure!(docs.len() == 28, "expected 28 docs, got {}", docs.len());

    let t_tok = Instant::now();
    let pairs: Vec<(String, String)> = docs.iter().map(|d| (query.clone(), d.clone())).collect();
    let encodings = tokenizer
        .encode_batch(pairs, true)
        .map_err(|e| anyhow::anyhow!("tokenize batch: {e}"))?;
    let tok_ms = t_tok.elapsed().as_millis();
    let batch = encodings.len();
    let max_len = encodings.iter().map(|e| e.get_ids().len()).max().unwrap();
    let total_tok: usize = encodings.iter().map(|e| e.get_ids().len()).sum();
    // length-sorted order, order-preserving pack (egr f2llm.rs:368-396)
    let mut order: Vec<usize> = (0..batch).collect();
    order.sort_by_key(|&i| encodings[i].get_ids().len());
    let mut sub_batches: Vec<Vec<usize>> = Vec::new();
    let mut start = 0usize;
    let mut batch_max = 0usize;
    for cursor in 0..order.len() {
        let len = encodings[order[cursor]].get_ids().len().max(1);
        let candidate_max = batch_max.max(len);
        let rows = cursor - start + 1;
        let cost = rows
            .saturating_mul(candidate_max)
            .saturating_mul(candidate_max);
        if cursor > start && cost > ATTENTION_UNITS {
            sub_batches.push(order[start..cursor].to_vec());
            start = cursor;
            batch_max = len;
        } else {
            batch_max = candidate_max;
        }
    }
    sub_batches.push(order[start..].to_vec());
    let sub_maxes: Vec<usize> = sub_batches
        .iter()
        .map(|sb| {
            sb.iter()
                .map(|&i| encodings[i].get_ids().len())
                .max()
                .unwrap()
        })
        .collect();
    eprintln!(
        "[{label}] tokenized {} pairs tok={}ms max_len={max_len} total_tokens={total_tok} \
         sub_batches={} lens={sub_maxes:?}",
        batch,
        tok_ms,
        sub_batches.len()
    );

    // ---- run one sub-batch (row-major padded to that sub-batch's max) ----
    let run_subbatch = |session: &mut Session, rows: &[usize]| -> Result<Vec<f32>> {
        let m = rows
            .iter()
            .map(|&i| encodings[i].get_ids().len())
            .max()
            .unwrap_or(1);
        let n = rows.len();
        let mut ids = vec![0i64; n * m];
        let mut mask = vec![0i64; n * m];
        for (r, &i) in rows.iter().enumerate() {
            let row_ids = encodings[i].get_ids();
            let row_mask = encodings[i].get_attention_mask();
            let base = r * m;
            for c in 0..row_ids.len() {
                ids[base + c] = row_ids[c] as i64;
                mask[base + c] = row_mask[c] as i64;
            }
        }
        let ids_arr = ndarray::Array2::<i64>::from_shape_vec((n, m), ids).context("ids shape")?;
        let mask_arr =
            ndarray::Array2::<i64>::from_shape_vec((n, m), mask).context("mask shape")?;
        let inputs = ort::inputs![
            "input_ids" => Tensor::from_array(ids_arr).context("ids tensor")?,
            "attention_mask" => Tensor::from_array(mask_arr).context("mask tensor")?,
        ];
        let outputs = session.run(inputs).context("hs1 inference")?;
        let logits = outputs["logits"]
            .try_extract_tensor::<f32>()
            .context("logits")?;
        let shape = logits.0.to_vec();
        anyhow::ensure!(
            shape.len() == 2 && shape[0] as usize == n && shape[1] == 1,
            "unexpected logits shape {shape:?}"
        );
        Ok(logits.1.to_vec())
    };

    // ---- first pass over all sub-batches (allocates the arena; peak driver) ----
    let t_run0 = Instant::now();
    let mut scores = vec![0f32; batch];
    for rows in &sub_batches {
        let logits = run_subbatch(&mut session, rows)?;
        for (r, &i) in rows.iter().enumerate() {
            scores[i] = logits[r];
        }
    }
    let run0_ms = t_run0.elapsed().as_millis();
    let (rss_after_run0, hwm_after_run0) = rss_mb();
    let (anon_after_run0, file_after_run0) = anon_file_mb();
    // Fingerprint all 28 scores so variants can be proven byte-identical on the
    // WHOLE pool, not just row 0. FNV-1a over the f32 bit patterns.
    let score_fp = {
        let mut h: u64 = 0xcbf29ce484222325;
        for s in &scores {
            for &b in &s.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    };

    // ---- timed loop: 5 repeats over the same sub-batched 28-pair call ----
    let reps = 5;
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        for rows in &sub_batches {
            let _ = run_subbatch(&mut session, rows)?;
        }
        times.push(t.elapsed().as_micros() as f64 / 1000.0);
    }
    let (rss_after_loop, hwm_after_loop) = rss_mb();
    let (anon_after_loop, file_after_loop) = anon_file_mb();
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let min = times.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = times.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    // ---- report (parseable single line) ----
    println!(
        "{label} first_score={:.6} score_fp={score_fp:016x}",
        scores[0]
    );
    println!(
        "RESULT variant={label} threads={threads} batch={batch} max_len={max_len} \
         sub_batches={} load_ms={load_ms} load_total_ms={load_total_ms} \
         rss_before={rss_before:.1} rss_after_load={rss_after_load:.1} \
         hwm_before={hwm_before:.1} hwm_after_load={hwm_after_load:.1} \
         rss_after_run0={rss_after_run0:.1} hwm_after_run0={hwm_after_run0:.1} \
         rss_after_loop={rss_after_loop:.1} hwm_after_loop={hwm_after_loop:.1} \
         anon_load={anon_after_load:.1} file_load={file_after_load:.1} \
         anon_run0={anon_after_run0:.1} file_run0={file_after_run0:.1} \
         anon_loop={anon_after_loop:.1} file_loop={file_after_loop:.1} \
         run0_ms={run0_ms} batch_mean_ms={mean:.1} batch_min_ms={min:.1} batch_max_ms={max:.1}",
        sub_batches.len()
    );
    eprintln!(
        "[{label}] load={load_ms}ms state_after_load={:.1}MB peak={hwm_after_loop:.1}MB \
         batch_mean={mean:.1}ms",
        rss_after_load - rss_before
    );
    Ok(())
}
