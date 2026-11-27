//! f2llm-80M on burn/Vulkan: the throughput sweep and the four numerics gates.
//!
//! **This module reaches no shipped path.** It is the measurement harness for
//! `bench/f2llm-gpu/REPORT.md`: nothing here is called by the daemon, the
//! registry or `--infer-runtime burn`. The model it drives is the existing
//! hand-written Qwen3 port in [`crate::burn_rt`] (safetensors -> f32 -> burn,
//! no ONNX import); this file adds no second implementation, it measures the
//! one that ships.
//!
//! ## Why the harness talks to `LoadedModel` instead of `Embedder`
//! `Embedder::embed_batch` re-tokenizes and re-buckets, so it cannot express
//! "this exact text, alone, and then the same text at row 7 of a 32-row padded
//! batch" — which is gate 1 and the whole point of it. `LoadedModel::embed`
//! takes already-built `Encoding`s, so the batch shape is the caller's, and the
//! pooled row is still chosen inside the port (`[row, len-1]`, never
//! `[row, max_len-1]`). Gates 2 and 3 go through `infer::embed_all` instead,
//! because parity with ort needs ONE batching rule for both arms.
//!
//! ## The traps this harness obeys
//! * Per-shape warmup: CubeCL's autotune is keyed on `(batch, seq)`, so the
//!   first forward of a new shape pays for its kernels. Each shape's first
//!   forward is discarded and reported as `warm_ms`; the timed rows follow it.
//!   A previous lane read one 18,210 ms warmup as a 5.8x regression.
//! * `rows x max_len^2` is capped before any forward ([`MAX_ATTENTION_UNITS`]).
//!   The requested sweep is deliberately ABOVE the shipped 1M unit budget —
//!   that is what a shape sweep is for — so the cap here is a safety bound
//!   (avoid a multi-GB arena), not the production scheduler.
//! * f32 only. The RX 580 reports `shaderFloat16 = false`; bf16 has no
//!   arithmetic path. The port widens BF16 -> f32 in the loader.
//! * Padding masks are booleans, not `-inf`; the port ORs pad with the causal
//!   mask, so a padded row's last real token is unaffected by its pads.
//!
//! ## VRAM and RSS
//! VRAM is this process's own drm accounting from `/proc/self/fdinfo`
//! (`drm-total-vram`, falling back to `drm-memory-vram`), MAX per device then
//! summed — the same arithmetic as `egr_core::daemon::vram`, copied here
//! because that module is crate-private and this binary must not change core
//! to read its own fd. Whole-card VRAM would include the desktop (~664 MB).
//! RSS is `VmHWM` from `/proc/self/status`: the kernel's own high-water mark,
//! so no sampler can miss a spike.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokenizers::{Encoding, Tokenizer};

use crate::ceremony::{self, Kind};
use crate::chunker;
use crate::infer::{self, LoadRequest, LoadedModel, RuntimeKind};
use crate::limits;
use crate::models::registry::{self, ModelSpec};

// The `stages` mode and its samplers, split out at the 35 KB cap. A child module
// so it can use this file's corpus/tokenizer/model helpers without widening them.
mod stages;

/// Default shapes. The first seven are the brief's table; `8x640` is the
/// dispatch test (same 5,120 tokens as `32x160`), `8x460` is ~1,800 chars and
/// the shape the ort comparison is quoted at.
const DEFAULT_SHAPES: &[(usize, usize)] = &[
    (1, 160),
    (8, 160),
    (32, 160),
    (64, 160),
    (8, 500),
    (32, 500),
    (64, 500),
    (8, 640),
    (8, 460),
];

/// Hard safety bound on `rows * seq^2` for one forward (attention scores are
/// `[rows, 16, seq, seq]` f32, so 40M units is ~2.6 GB before softmax).
/// Production `embed_all` uses 1M; this sweep is intentionally past it.
const MAX_ATTENTION_UNITS: usize = 40_000_000;

/// What one forward measured.
struct Row {
    rows: usize,
    seq: usize,
    warm_ms: u64,
    ms: [u64; 3],
    vram_mb: Option<u64>,
}

impl Row {
    fn best(&self) -> u64 {
        self.ms.iter().copied().min().unwrap_or(1).max(1)
    }
    fn median(&self) -> u64 {
        let mut v = self.ms;
        v.sort_unstable();
        v[1].max(1)
    }
    fn tok_s(&self) -> f64 {
        (self.rows * self.seq) as f64 / (self.best() as f64 / 1000.0)
    }
    fn chunks_s(&self) -> f64 {
        self.rows as f64 / (self.best() as f64 / 1000.0)
    }
}

/// `f2llm-bench <gates|bench|stages> [--arm burn|ort] [--json] [--shapes r:s,r:s]`.
pub fn cli(args: impl Iterator<Item = String>) -> Result<()> {
    let mut mode: Option<String> = None;
    let mut arm = "burn".to_string();
    let mut json = false;
    let mut shapes: Option<String> = None;
    let mut corpus: Option<PathBuf> = None;

    let mut it = args.peekable();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json = true,
            "--arm" => {
                arm = it.next().context("--arm needs a value")?;
                anyhow::ensure!(
                    arm == "burn" || arm == "ort",
                    "--arm must be `burn` or `ort`, got {arm:?}"
                );
            }
            "--shapes" => shapes = Some(it.next().context("--shapes needs a value")?),
            "--corpus" => {
                corpus = Some(PathBuf::from(it.next().context("--corpus needs a value")?))
            }
            other if other.starts_with('-') => {
                anyhow::bail!(
                    "unknown flag {other:?}; usage: f2llm-bench <gates|bench> [--arm burn|ort] [--json]"
                )
            }
            other => {
                anyhow::ensure!(mode.is_none(), "two modes given: {mode:?} and {other:?}");
                mode = Some(other.to_string());
            }
        }
    }
    let mode = mode.context("a mode is required: `gates`, `bench` or `stages`")?;
    match mode.as_str() {
        "gates" => gates(corpus.as_deref(), json),
        "bench" => bench(arm_kind(&arm)?, shapes.as_deref(), json),
        "stages" => stages::run(json),
        other => anyhow::bail!("unknown mode {other:?}; use `gates`, `bench` or `stages`"),
    }
}

fn arm_kind(raw: &str) -> Result<RuntimeKind> {
    match raw {
        "burn" => Ok(RuntimeKind::Burn),
        "ort" => Ok(RuntimeKind::Ort),
        other => anyhow::bail!("arm must be `burn` or `ort`, got {other:?}"),
    }
}

fn spec() -> &'static ModelSpec {
    registry::by_cli_name("f2llm").expect("the registry carries f2llm")
}

// ---------------------------------------------------------------------------
// model + tokenizer
// ---------------------------------------------------------------------------

/// Load one arm's weights through the crate's own seam, so the harness and the
/// daemon use the same loader (an A/B of two loaders would prove nothing).
fn open_arm(kind: RuntimeKind) -> Result<(Box<dyn LoadedModel>, u64)> {
    let spec = spec();
    let dir = spec.dir();
    let file = spec
        .weights
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, f)| *f)
        .with_context(|| format!("f2llm has no weight file for {} — registry", kind.as_str()))?;
    let weights = dir.join(file);
    anyhow::ensure!(
        weights.is_file(),
        "missing {} — see models/f2llm80/SHA256SUMS",
        weights.display()
    );
    let req = LoadRequest {
        weights: &weights,
        model_name: spec.name,
        dim: spec.dim,
        pooling: spec.pooling,
        graph: spec.graph,
        output: "last_hidden_state",
    };
    let t = Instant::now();
    let model = infer::runtime(kind)?.load(&req).with_context(|| {
        format!(
            "load f2llm through {} from {}",
            kind.as_str(),
            weights.display()
        )
    })?;
    let ms = t.elapsed().as_millis() as u64;
    Ok((model, ms))
}

fn open_tokenizer() -> Result<(Tokenizer, u64)> {
    let spec = spec();
    let path = spec.tokenizer_path(&spec.dir());
    let lim = limits::resolve(spec.ceremony)?.context("f2llm must have a token-limit policy")?;
    let t = Instant::now();
    let mut tok = Tokenizer::from_file(&path)
        .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", path.display()))?;
    tok.with_truncation(Some(tokenizers::TruncationParams {
        max_length: lim.token_limit,
        ..Default::default()
    }))
    .map_err(|e| anyhow::anyhow!("set truncation: {e}"))?;
    Ok((tok, t.elapsed().as_millis() as u64))
}

fn token_limit() -> usize {
    limits::resolve(spec().ceremony)
        .ok()
        .flatten()
        .map(|l| l.token_limit)
        .unwrap_or(limits::DEFAULT_TOKEN_LIMIT)
}

// ---------------------------------------------------------------------------
// corpus + queries
// ---------------------------------------------------------------------------

struct Chunk {
    path: String,
    start_line: u32,
    /// The string handed to the model (ceremony applied).
    text: String,
}

/// Walk `probe/corpus` and chunk every UTF-8 file.
///
/// Deliberately NOT `egr index`'s walk: both arms embed the same chunk list, so
/// parity does not depend on the filter, and the ranking gate is a
/// burn-vs-ort comparison rather than a claim about the shipped index.
fn corpus_chunks(root: &Path) -> Result<Vec<Chunk>> {
    let mut files = Vec::new();
    walk(root, &mut files)?;
    files.sort();
    let mut out = Vec::new();
    for path in files {
        let Ok(body) = std::fs::read_to_string(&path) else {
            // Binary or non-UTF-8: skipped BY NAME in the report, not silently.
            eprintln!("[f2llm-bench] skip non-UTF-8 {}", path.display());
            continue;
        };
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .to_string();
        for c in chunker::chunk(&body) {
            out.push(Chunk {
                path: rel.clone(),
                start_line: c.start_line,
                text: ceremony::document(Kind::F2llm, "file", &rel, &c.text),
            });
        }
    }
    Ok(out)
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry.with_context(|| format!("iterate {}", dir.display()))?;
        let path = entry.path();
        let ty = entry
            .file_type()
            .with_context(|| format!("stat {}", path.display()))?;
        if ty.is_dir() {
            walk(&path, out)?;
        } else if ty.is_file() {
            if entry.metadata().map(|m| m.len() > 2 << 20).unwrap_or(false) {
                eprintln!("[f2llm-bench] skip >2 MiB {}", path.display());
                continue;
            }
            out.push(path);
        }
    }
    Ok(())
}

struct Query {
    text: String,
    expected: String,
}

/// `probe/queries.tsv` is `stratum, category, query, expected_path`.
fn queries(root: &Path) -> Result<Vec<Query>> {
    let path = root.join("../queries.tsv");
    let body = std::fs::read_to_string(&path)
        .with_context(|| format!("read {} (pass --corpus)", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in body.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        anyhow::ensure!(
            cols.len() >= 4,
            "{}:{} has {} columns, expected 4 (stratum, category, query, expected_path)",
            path.display(),
            i + 1,
            cols.len()
        );
        out.push(Query {
            text: ceremony::query(Kind::F2llm, "code retrieval", cols[2]),
            expected: cols[3].to_string(),
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// gates
// ---------------------------------------------------------------------------

fn gates(corpus: Option<&Path>, json: bool) -> Result<()> {
    let corpus = corpus.map(Path::to_path_buf).unwrap_or_else(corpus_root);
    let chunks = corpus_chunks(&corpus)?;
    anyhow::ensure!(!chunks.is_empty(), "no chunks under {}", corpus.display());
    let qs = queries(&corpus)?;
    let (tok, tok_ms) = open_tokenizer()?;
    let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();

    // ORT first, burn second: the int8 session is dropped before the f32
    // weights are read, so peak host RAM is one model, not two.
    eprintln!(
        "[f2llm-bench] gate: ort on {} chunks / {} queries",
        texts.len(),
        qs.len()
    );
    let (mut ort, ort_load_ms) = open_arm(RuntimeKind::Ort)?;
    let (ort_vecs, _) = infer::embed_all(&mut *ort, &tok, &texts, 1_000_000, token_limit())?;
    let ort_q: Vec<Vec<f32>> = {
        let qt: Vec<String> = qs.iter().map(|q| q.text.clone()).collect();
        let (v, _) = infer::embed_all(&mut *ort, &tok, &qt, 1_000_000, token_limit())?;
        v
    };
    drop(ort);
    eprintln!("[f2llm-bench] gate: ort dropped; loading burn");

    let (mut burn, burn_load_ms) = open_arm(RuntimeKind::Burn)?;
    let (burn_vecs, _) = infer::embed_all(&mut *burn, &tok, &texts, 1_000_000, token_limit())?;
    let burn_q: Vec<Vec<f32>> = {
        let qt: Vec<String> = qs.iter().map(|q| q.text.clone()).collect();
        let (v, _) = infer::embed_all(&mut *burn, &tok, &qt, 1_000_000, token_limit())?;
        v
    };

    // ---- gate 1: alone vs inside a padded 32-row batch ---------------------
    // The target is placed at a different row in each rep, so a row-indexing
    // bug cannot hide behind "always row 0". Others are the longest chunks
    // BELOW `PAD_MAX`, which guarantees real padding for every target under it.
    //
    // The bound is load-bearing, not tidiness: `rows x max_len^2` is the
    // attention arena. The corpus carries a minified bundle, so "the 32 longest
    // chunks" reached ~1,050 tokens each and asked cubecl for 2.36 GB for one
    // gate forward (measured 2026-11-26: `can't allocate buffer of size:
    // 2362318848`). 384 tokens keeps the batch near 260 MB.
    const PAD_MAX: usize = 384;
    let encs = tok
        .encode_batch(texts.iter().map(String::as_str).collect::<Vec<_>>(), true)
        .map_err(|e| anyhow::anyhow!("tokenize corpus: {e}"))?;
    let mut by_len: Vec<Encoding> = encs.clone();
    by_len.sort_by_key(|e| e.get_ids().len());
    let pad_batch: Vec<Encoding> = by_len
        .iter()
        .rev()
        .filter(|e| e.get_ids().len() <= PAD_MAX)
        .take(32)
        .cloned()
        .collect();
    anyhow::ensure!(
        pad_batch.len() >= 2,
        "gate 1 needs at least 2 chunks of <= {PAD_MAX} tokens"
    );
    let pad_rows = pad_batch.len();
    let pad_max = pad_batch
        .iter()
        .map(|e| e.get_ids().len())
        .max()
        .unwrap_or(0);
    let mut self_min = f32::INFINITY;
    let mut self_max_abs = 0f32;
    let mut reps = 0usize;
    let mut padded_reps = 0usize;
    for (r, target) in by_len.iter().take(8).enumerate() {
        let alone = burn.embed(std::slice::from_ref(target))?;
        let mut batch = pad_batch.clone();
        let pos = (r * 3).min(batch.len().saturating_sub(1));
        batch[pos] = target.clone();
        let padded_len = batch.iter().map(|e| e.get_ids().len()).max().unwrap_or(0);
        if padded_len > target.get_ids().len() {
            padded_reps += 1;
        }
        let pooled = burn.embed(&batch)?;
        let a = &alone.vectors[0];
        let b = &pooled.vectors[pos];
        let cos = cosine(a, b).context("gate 1: degenerate vector")?;
        let abs = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        self_min = self_min.min(cos);
        self_max_abs = self_max_abs.max(abs);
        reps += 1;
    }

    // ---- gate 4: two identical forwards are bit-identical ------------------
    let first = &burn.embed(&pad_batch)?.vectors;
    let second = &burn.embed(&pad_batch)?.vectors;
    let bit_identical = first.len() == second.len()
        && first.iter().zip(second).all(|(a, b)| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        });

    // ---- gate 2: cosine against the shipped int8 ONNX ----------------------
    let mut cosines: Vec<f32> = Vec::with_capacity(burn_vecs.len());
    for (i, (a, b)) in burn_vecs.iter().zip(&ort_vecs).enumerate() {
        cosines.push(cosine(a, b).with_context(|| format!("gate 2: degenerate vector at {i}"))?);
    }
    let (min, p10, median, mean) = stats(&cosines);

    // ---- gate 3: top-10 SET and ORDER agreement ---------------------------
    // A set-identical query whose ORDER moved is a swap too, but it is a
    // different failure from losing a chunk out of the 10. Both are counted,
    // and every set difference is named with the query's expected path so a
    // reader can tell noise from a regression. NOTE: `expected` is `quick`'s
    // answer (BM25 + static + hs1), not f2llm's — this gate measures ARM
    // AGREEMENT, not retrieval quality, and a paraphrased query missing its
    // expected file is a property of the 80M embedder, not of the port.
    let mut order_identical = 0usize;
    let mut set_identical = 0usize;
    let mut overlap_sum = 0usize;
    let mut overlap_min = usize::MAX;
    let mut sample: Vec<String> = Vec::new();
    let mut swaps: Vec<String> = Vec::new();
    for (qi, q) in qs.iter().enumerate() {
        let b = rank(&burn_q[qi], &burn_vecs, &chunks);
        let o = rank(&ort_q[qi], &ort_vecs, &chunks);
        let set_b: std::collections::HashSet<_> = b.iter().cloned().collect();
        let set_o: std::collections::HashSet<_> = o.iter().cloned().collect();
        let inter = set_b.intersection(&set_o).count();
        overlap_sum += inter;
        overlap_min = overlap_min.min(inter);
        if b == o {
            order_identical += 1;
        }
        if inter == 10 {
            set_identical += 1;
        }
        let label = q.text.rsplit("Query: ").next().unwrap_or("");
        if qi < 3 {
            let fmt = |v: &[(String, u32)]| {
                v.iter()
                    .map(|(p, l)| format!("{p}:{l}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            sample.push(format!("{label}: burn [{}] ort [{}]", fmt(&b), fmt(&o)));
        }
        if inter == 10 {
            continue;
        }
        let only_b: Vec<_> = set_b.difference(&set_o).collect();
        let only_o: Vec<_> = set_o.difference(&set_b).collect();
        swaps.push(format!(
            "q{qi} {label:?}: overlap {inter}/10; burn-only {only_b:?} ort-only {only_o:?} (expected {})",
            q.expected
        ));
    }
    let overlap_mean = overlap_sum as f64 / qs.len().max(1) as f64;

    let vram = vram_mb();
    let hwm = rss_hwm_mb();

    if json {
        let swap_json: Vec<String> = swaps.iter().map(|s| crate::commands::json_str(s)).collect();
        println!(
            "{{\"mode\":\"gates\",\"chunks\":{},\"queries\":{},\"tokenizer_ms\":{tok_ms},\
             \"ort_load_ms\":{ort_load_ms},\"burn_load_ms\":{burn_load_ms},\
             \"self_consistency\":{{\"pairs\":{reps},\"pad_rows\":{pad_rows},\"pad_max_len\":{pad_max},\"strictly_padded_reps\":{padded_reps},\"min_cos\":{self_min:.9},\"max_abs\":{self_max_abs:.9}}},\
             \"determinism\":{{\"rows\":{},\"bit_identical\":{bit_identical}}},\
             \"ort_agreement\":{{\"n\":{},\"min\":{min:.6},\"p10\":{p10:.6},\"median\":{median:.6},\"mean\":{mean:.6}}},\
             \"ranking\":{{\"queries\":{},\"set_identical_top10\":{set_identical},\"order_identical_top10\":{order_identical},\"mean_overlap\":{overlap_mean:.2},\"min_overlap\":{overlap_min},\"swaps\":[{}]}},\
             \"vram_mb\":{},\"rss_hwm_mb\":{hwm}}}",
            texts.len(),
            qs.len(),
            pad_batch.len(),
            cosines.len(),
            qs.len(),
            swap_json.join(","),
            vram.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
        );
    } else {
        println!("f2llm-bench gates");
        println!("  load: tokenizer {tok_ms} ms, ort {ort_load_ms} ms, burn {burn_load_ms} ms");
        println!(
            "  gate 1 self-consistency: {reps} texts (pad batch {pad_rows} rows, max_len {pad_max}, {padded_reps} strictly padded), min cos {self_min:.9}, max abs {self_max_abs:.9}"
        );
        println!(
            "  gate 4 determinism: {} rows bit-identical = {bit_identical}",
            pad_batch.len()
        );
        println!(
            "  gate 2 vs ort int8: n {} min {min:.6} p10 {p10:.6} median {median:.6} mean {mean:.6}",
            cosines.len()
        );
        println!(
            "  gate 3 ranking: {set_identical}/{} top-10 SET-identical, {order_identical}/{} order-identical (overlap mean {overlap_mean:.2}, min {overlap_min})",
            qs.len(),
            qs.len()
        );
        for s in &sample {
            println!("    top-10 {s}");
        }
        for s in &swaps {
            println!("    {s}");
        }
        println!(
            "  VRAM {} MB, VmHWM {hwm} MB",
            vram.map(|v| v.to_string()).unwrap_or_else(|| "?".into())
        );
    }
    Ok(())
}

/// `(path, start_line)` of the 10 closest chunks, in order.
fn rank(query: &[f32], vectors: &[Vec<f32>], chunks: &[Chunk]) -> Vec<(String, u32)> {
    let mut scored: Vec<(f32, usize)> = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| (cosine(query, v).unwrap_or(-1.0), i))
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored
        .into_iter()
        .take(10)
        .map(|(_, i)| (chunks[i].path.clone(), chunks[i].start_line))
        .collect()
}

// ---------------------------------------------------------------------------
// bench
// ---------------------------------------------------------------------------

fn bench(kind: RuntimeKind, shapes: Option<&str>, json: bool) -> Result<()> {
    let shapes = parse_shapes(shapes)?;
    let (mut model, load_ms) = open_arm(kind)?;
    let ids = sample_ids(&shapes)?;

    let sampler = VramPeak::start();
    let mut rows = Vec::with_capacity(shapes.len());
    for &(n, seq) in &shapes {
        anyhow::ensure!(n > 0 && seq > 0, "shape {n}x{seq} must be positive");
        let units = n.saturating_mul(seq).saturating_mul(seq);
        anyhow::ensure!(
            units <= MAX_ATTENTION_UNITS,
            "shape {n}x{seq} is {units} attention units, over the harness cap \
             {MAX_ATTENTION_UNITS} (scores would be {} MB f32)",
            units * 16 * 4 / (1 << 20)
        );
        if units > 1_000_000 {
            eprintln!(
                "[f2llm-bench] {n}x{seq} = {units} units, past the shipped 1M embed_all budget \
                 — this row is a shape probe, not a shipped-path number"
            );
        }
        let enc = encoding_of(&ids, seq);
        let batch = vec![enc; n];

        let t = Instant::now();
        let warm = model.embed(&batch)?;
        anyhow::ensure!(
            warm.vectors.len() == n,
            "shape {n}x{seq}: {} vectors",
            warm.vectors.len()
        );
        let warm_ms = t.elapsed().as_millis() as u64;

        let mut ms = [0u64; 3];
        for slot in ms.iter_mut() {
            let t = Instant::now();
            let out = model.embed(&batch)?;
            anyhow::ensure!(out.vectors.len() == n, "shape {n}x{seq}: short batch");
            *slot = t.elapsed().as_millis() as u64;
        }
        rows.push(Row {
            rows: n,
            seq,
            warm_ms,
            ms,
            vram_mb: vram_mb(),
        });
    }
    let vram_peak = sampler.stop();
    let hwm = rss_hwm_mb();
    let device = std::env::var("EGR_BURN_DEVICE").unwrap_or_else(|_| "default".into());

    if json {
        let rows_json: Vec<String> = rows
            .iter()
            .map(|r| {
                format!(
                    "{{\"rows\":{},\"seq\":{},\"warm_ms\":{},\"ms_best\":{},\"ms_median\":{},\
                     \"ms_all\":[{},{},{}],\"tok_s\":{:.1},\"chunks_s\":{:.2},\"vram_mb\":{}}}",
                    r.rows,
                    r.seq,
                    r.warm_ms,
                    r.best(),
                    r.median(),
                    r.ms[0],
                    r.ms[1],
                    r.ms[2],
                    r.tok_s(),
                    r.chunks_s(),
                    r.vram_mb
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "null".into()),
                )
            })
            .collect();
        println!(
            "{{\"mode\":\"bench\",\"arm\":\"{}\",\"device\":{},\"load_ms\":{load_ms},\
             \"peak_vram_mb\":{},\"rss_hwm_mb\":{hwm},\"shapes\":[{}]}}",
            kind.as_str(),
            crate::commands::json_str(&device),
            vram_peak
                .map(|v| v.to_string())
                .unwrap_or_else(|| "null".into()),
            rows_json.join(",")
        );
    } else {
        println!(
            "f2llm-bench {} on {device} (load {load_ms} ms, peak VRAM {} MB, VmHWM {hwm} MB)",
            kind.as_str(),
            vram_peak
                .map(|v| v.to_string())
                .unwrap_or_else(|| "?".into())
        );
        for r in &rows {
            println!(
                "  {}x{}: warm {} ms | best {} / med {} ms (runs {:?}) = {:.1} tok/s, {:.2} chunks/s, VRAM {} MB",
                r.rows,
                r.seq,
                r.warm_ms,
                r.best(),
                r.median(),
                r.ms,
                r.tok_s(),
                r.chunks_s(),
                r.vram_mb
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "?".into())
            );
        }
    }
    Ok(())
}

/// Host-side breakdown of one page: what a 4-row batch costs OFF the card.
///
/// The runtime prints `[burn-stages]` lines when `EGR_BURN_STAGES` is set; this
/// mode turns them on and adds the pieces the runtime cannot see (tokenisation)
/// plus RSS at the four points that answer "what are those resident bytes?".
/// Deliberately a handful of pages, not a sweep: the user is watching the
/// process table.
fn parse_shapes(raw: Option<&str>) -> Result<Vec<(usize, usize)>> {
    let Some(raw) = raw else {
        return Ok(DEFAULT_SHAPES.to_vec());
    };
    let mut out = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (r, s) = part
            .split_once(':')
            .with_context(|| format!("shape {part:?} is not rows:seq"))?;
        out.push((
            r.trim()
                .parse()
                .with_context(|| format!("shape {part:?}: bad rows"))?,
            s.trim()
                .parse()
                .with_context(|| format!("shape {part:?}: bad seq"))?,
        ));
    }
    anyhow::ensure!(!out.is_empty(), "--shapes produced no shapes");
    Ok(out)
}

/// A pool of REAL token ids, taken from the corpus, to cycle up to any length.
/// The vocabulary row a real token selects has the same cost as any other; using
/// real ids keeps the gather honest without pretending the numbers are semantic.
fn sample_ids(shapes: &[(usize, usize)]) -> Result<Vec<u32>> {
    let need = shapes.iter().map(|(_, s)| *s).max().unwrap_or(160);
    let (tok, _) = open_tokenizer()?;
    let sample = "let token vector embeddings share one vocabulary table; ";
    let enc = tok
        .encode(sample, true)
        .map_err(|e| anyhow::anyhow!("tokenize id sample: {e}"))?;
    let base: Vec<u32> = enc.get_ids().to_vec();
    anyhow::ensure!(!base.is_empty(), "id sample tokenized to nothing");
    let mut ids = Vec::with_capacity(need);
    while ids.len() < need {
        ids.extend_from_slice(&base);
    }
    ids.truncate(need);
    // `truncate` keeps the longest shape's prefix; each shape slices it.
    Ok(ids)
}

/// Exact-length encoding. `ids` is cycled/sliced to `seq`, which is what makes
/// "1x160" mean 160 tokens rather than "about 160 words".
fn encoding_of(ids: &[u32], seq: usize) -> Encoding {
    let ids: Vec<u32> = ids.iter().copied().cycle().take(seq).collect();
    Encoding::new(
        ids.clone(),
        vec![0; seq],
        vec![String::new(); seq],
        vec![None; seq],
        vec![(0, 0); seq],
        vec![0; seq],
        vec![1; seq],
        Vec::new(),
        Default::default(),
    )
}

// ---------------------------------------------------------------------------
// arithmetic + telemetry
// ---------------------------------------------------------------------------

fn cosine(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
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

fn stats(v: &[f32]) -> (f32, f32, f32, f32) {
    if v.is_empty() {
        return (f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let min = s[0];
    let p10 = s[(s.len() as f64 * 0.10) as usize];
    let median = s[s.len() / 2];
    let mean = s.iter().sum::<f32>() / s.len() as f32;
    (min, p10, median, mean)
}

fn corpus_root() -> PathBuf {
    egr_core::repo_root().join("probe").join("corpus")
}

/// This process's VRAM in MiB: MAX `drm-total-vram` per device, summed.
/// Same arithmetic as `egr_core::daemon::vram` (crate-private there).
fn vram_mb() -> Option<u64> {
    let dir = format!("/proc/{}/fdinfo", std::process::id());
    let entries = std::fs::read_dir(&dir).ok()?;
    let mut per_device: Vec<(String, u64)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let Some((dev, kib)) = file_vram(&text) else {
            continue;
        };
        match per_device.iter_mut().find(|(d, _)| *d == dev) {
            Some((_, have)) => *have = (*have).max(kib),
            None => per_device.push((dev, kib)),
        }
    }
    Some(per_device.iter().map(|(_, kib)| *kib).sum::<u64>() / 1024)
}

fn file_vram(text: &str) -> Option<(String, u64)> {
    let mut legacy = None;
    let mut dev = String::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        if key.trim() == "drm-pdev" {
            dev = value.to_string();
            continue;
        }
        let value = value.strip_suffix("KiB").unwrap_or(value).trim();
        let Ok(kib) = value.parse::<u64>() else {
            continue;
        };
        match key.trim() {
            "drm-total-vram" => return Some((dev, kib)),
            "drm-memory-vram" => legacy = Some(kib),
            _ => {}
        }
    }
    legacy.map(|kib| (dev, kib))
}

fn rss_hwm_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|l| {
                l.strip_prefix("VmHWM:")?
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .ok()
            })
        })
        .map(|kb| kb / 1024)
        .unwrap_or(0)
}

/// 100 ms VRAM sampler. The peak of a forward happens inside it, so reading
/// before/after would miss it (the same reason `daemon::vram` samples).
struct VramPeak {
    stop: Arc<AtomicBool>,
    peak: Arc<AtomicU64>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl VramPeak {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(0));
        let (s, p) = (stop.clone(), peak.clone());
        let handle = std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                if let Some(mb) = vram_mb() {
                    p.fetch_max(mb, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        Self {
            stop,
            peak,
            handle: Some(handle),
        }
    }

    fn stop(mut self) -> Option<u64> {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        Some(self.peak.load(Ordering::Relaxed)).filter(|v| *v > 0)
    }
}
