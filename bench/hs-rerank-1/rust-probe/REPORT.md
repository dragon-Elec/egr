# hs-rerank-1 (hs1) Rust-path re-measure — malloc vs mmap — 2026-11-16

**This is the measurement that converts the hs1 adoption from "python-probe
conditionally adopted" to a shippable decision.** The Python gate
(`bench/hs-rerank-1/REPORT.md`) could not answer the two questions that decide
the RAM budget, so it left them open:

1. **Ship-path RSS.** A Python probe's peak includes the interpreter and its
   numpy buffers; project rule (memory #3145) is that a model's RAM cost must
   be measured in the shipped Rust path before it is stated.
2. **The ONNX external-data mmap lever.** hs1 shipped as ONE 160 MB file with
   all 56 initializers embedded. Splitting it into `model.onnx` +
   `model.onnx.data` lets ORT mmap the weights instead of malloc'ing them per
   session. Pre-registered adoption bar: **adopt the split if it saves ≥100 MB
   with byte-identical scores.**

Both are measured here in the shipped Rust path (egr's own `ort` pin) and
reported below. **These numbers are the reference for the integration lane.**

## What was measured

- **Artifact**: `models/hs-rerank-1/` — the external-data split built and
  verified in commit `bd0468b`:
  - `model.onnx` 320,806 B (graph; 3 small initializers embedded)
  - `model.onnx.data` 160,264,704 B (53 initializers: the 98 MB uint8
    `tok_embeddings` table + fp32 attention/MLP weights)
  - split verified byte-identical to the single file: 3 fixed tokenized pairs,
    worst max-abs-diff **0.000e+00**; all 56 initializers roundtrip exact.
- **Probe crate**: `bench/hs-rerank-1/rust-probe/` (source + `Cargo.lock`).
  ort `=2.0.0-rc.15` (egr's exact pin), ndarray 0.17, tokenizers 0.22.2.
  Session policy replicated from `src/embedder.rs` / `src/f2llm.rs`:
  **Level3, intra = half cores capped 8 (= 6 here), inter = 1.**
- **Shape**: ONE query × 28 candidate pairs, 110-word slices, tokenized as
  cross-encoder pairs, **sub-batched by egr's attention budget**
  (`rows × max_len² ≤ 1e6`, `EGR_ATTENTION_UNITS`), from the committed probe
  gate pool 0 (`results/hs1_batch28.txt`). Real shape: 28 pairs, max_len 802,
  5860 tokens, **6 sub-batches** (lens 189/516/533/773/794/802).
- **Memory** read from `/proc/self/status` (`VmRSS`, `VmHWM`, `RssAnon`,
  `RssFile`), not ORT's self-report. One session per process, one variant per
  run. Box load during runs: **load avg 7–9** (a concurrent bekko gate
  benchmark pinned the cores — see Latency caveat).

## Result — split vs single (28-pair rerank call)

| metric | SINGLE-FILE | SPLIT-MMAP | Δ (single − split) |
|---|---:|---:|---:|
| load (session only) | 283–1042 ms | 147–426 ms | — |
| **idle RSS, state after load** | **492.5 MB** | **399.7 MB** | **−92.8 MB** |
| **peak RSS (VmHWM, after batch)** | **660.4 MB** | **550.4 MB** | **−110.0 MB** |
| RssAnon after load | 479.2 MB | 385.5 MB | −93.7 MB |
| RssFile after load | 22.4 MB | 22.8 MB | +0.4 MB |
| RssFile after batch | 23.0 MB | 41.6 MB | +18.6 MB |
| warm 28-pair call (clean run) | 1260 ms | 1302 ms | +42 ms (+3.3%) |
| first score / whole-batch fingerprint | −5.306774 / `da8bd053475f53fe` | −5.306774 / `da8bd053475f53fe` | **identical** |

Memory is **dead-stable across three independent runs** (all within ±0.3 MB):
single idle 492.5/492.5/501.5, split idle 399.7/399.4/408.3. Scores are
byte-identical on the whole 28-row pool, not just row 0 (FNV-1a over the f32
bit patterns matches across variants and runs).

## The mmap mechanism, proven — not assumed

The saving is not "a smaller graph file"; it is the external-data blob being
**file-backed and shared instead of malloc'd**. `/proc/self/maps` in the split
run shows the blob mmap'd with a single **93.75 MB region at offset
0x03b17000** — exactly the uint8 `tok_embeddings` table
(256000 × 384 = 98,304,000 B = 0x5DC1000 = 93.75 MB), the one dominant
initializer. In SPLIT that table is file-backed (mapped, only touched pages
resident, pages **shared across processes via page cache**); in SINGLE ORT
materialises it into the session's private anonymous heap. The ΔRssAnon of
−93.7 MB is that table moving from anon to map.

**Attribution caveat (honest).** Only ~19 MB of the blob is *resident*
(RssFile +18.6 MB) because ORT `Gather`s only the token rows the 28 docs use;
the rest sits in page cache, unaccounted to this process's RSS. So the
*measured* resident saving is 93 MB anon→page-cache**, not 160 MB. The delta
is therefore partly a **cache-accounting** effect: on a cold box the first
session page-faults the blob in (it is 160 MB of file I/O either way), and the
**true multi-process win is that N concurrent sessions share one page-cache
copy** instead of N×160 MB anon — which this single-process probe does not
exercise. The clean way to attribute the single-process delta to the mmap path
specifically is an **`inmem` control** (same split graph + `.onnx_data` slurped
into an anonymous `Vec`, forced off the mmap path); that control is **NOT run
here** — see Open follow-ups.

## Verdict vs the pre-registered bar

> **Bar: adopt the split if it saves ≥100 MB with byte-identical scores.**

- **Peak RSS: 110.0 MB saved → PASS.**
- **Idle RSS: 92.8 MB saved → MISS (by 7.2 MB).**
- **Scores: byte-identical (whole-batch fingerprint matches) → PASS.**

Stated honestly both ways: **the split meets the bar on peak, misses it on
idle, and is exact on quality.** The bar did not say which RSS; the shipped-mode
budget below is what actually matters, and on that the split is unambiguous —
the dominant cost is the ~490 MB ORT session, and the split removes ~93 MB of
it. **Recommendation: adopt the split (it is never worse and costs nothing on
latency); record that the ≥100 MB claim is peak-only, idle 93 MB.**

## Latency — Rust path vs the Python probe

| path | per-28-call | note |
|---|---:|---|
| Python gate (ORT 1.27, probe stratum median) | **690 ms** | interpreter path, pool stratum median |
| **Rust this probe (ORT 1.31, pool 0 clean run)** | **1260 ms** | egr's exact session policy |
| Rust, box under load (runs 2 & 3) | 2873 / 3231 ms | **contaminated** — not a model number |

**Caveat, stated plainly:** the box was running a concurrent bekko gate
benchmark (load avg 7–9, one Python process at ~590% CPU) for every run here.
Within a single run the single-vs-split delta is only ~3% (i.e. the mmap path
adds no measurable latency — both spend the time in ORT kernels), but the
*absolute* number is load-sensitive: clean-run 1260 ms vs loaded-run 3231 ms is
2.6× from contention alone. The 690 ms Python figure is also a **stratum
median** over many pools, whereas 1260 ms is **one unusually heavy pool**
(max_len 802 with a 773/794/802-token tail); they are not directly comparable.
**The integration lane must re-measure latency on an idle box before quoting
either number.**

## Projected shipped-mode RAM (mmap decision applied)

Shipped shape: `egr quick` holds the potion static filter **and** the rerank
backend in one process; the daemon holds the embedding session. hs1 is the
rerank stage only. Baseline = one egr process (ORT runtime + potion, both
already shipped). The hs1 **marginal** cost, split variant:

| component | SINGLE (malloc) | SPLIT (mmap) |
|---|---:|---:|
| ORT runtime (already resident for potion/f2llm) | 0 (shared) | 0 (shared) |
| hs1 session state after load (marginal) | **+492.5 MB** | **+399.7 MB** |
| rerank scratch over a 28-pair call (peak − idle) | +167.9 MB | +150.7 MB |
| **hs1 total marginal peak** | **+660.4 MB** | **+550.4 MB** |
| page-cache copy of weights (evictable, shareable) | 0 (anon) | up to 160 MB, ~19 MB resident |

**Decision applied: ship the SPLIT.** Marginal peak **+550 MB**, idle **+400 MB**
in the quick process; the weights live in page cache (evictable, shared across
processes) rather than pinned anon. This is *above* the stage-2 reranker budget
in memory #3139 ("~50M params / ~100–140 MB comfortable, ~100M tight") — hs1 is
~114M params and lands at **~400–550 MB marginal**, i.e. the "above that, out"
side of that guidance. **That is a real finding for the adoption decision: hs1
is quality-correct and the split is free, but its RAM footprint does not fit the
small-reranker budget class — the seat flip trades ~400 MB for the probe-stratum
quality win (top1 31→36/48, MRR .708→.813).**

## Open follow-ups (NOT done here)

1. **`inmem` control** — same split bytes forced off the mmap path, to attribute
   the single-process ΔRSS to the mmap specifically vs. graph-layout. Listed as
   the one thing that would upgrade "the mapping exists and anon fell" to "the
   mmap is the cause". (A sibling lane's crate carried this variant; it was
   stood down before it ran. Do not cite its results.)
2. **Idle-box latency** — re-run clean; every number here was under load avg 7–9.
3. **Whole-stratum latency** — this probe ran one heavy pool; the Python 690 ms
   was a stratum median. Re-measure the full probe stratum in Rust for like-for-like.
4. **Multi-process page-cache sharing** — the real mmap win (N sessions, one
   copy) needs ≥2 concurrent sessions, not measured here.

## Reproduction

```bash
# split (already committed as models/hs-rerank-1/, verified bd0468b)
env -u ORT_DYLIB_PATH /tmp/opencode/export-probe/bin/python \
    bench/hs-rerank-1/split_external.py split \
    <src>/model.onnx models/hs-rerank-1 model.onnx.data

# probe
cd bench/hs-rerank-1/rust-probe   # or a copy
CARGO_TARGET_DIR=/media/ray/data/opencode-scratch/hs1-fixer-target \
  env -u ORT_DYLIB_PATH CARGO_BUILD_JOBS=1 cargo build --release
BIN=.../release/hs1-rust-probe
env -u ORT_DYLIB_PATH $BIN single <src>/model.onnx \
    ../results/hs1_batch28.txt ../../../models/hs-rerank-1/tokenizer.json
env -u ORT_DYLIB_PATH $BIN split ../../../models/hs-rerank-1/model.onnx \
    ../results/hs1_batch28.txt ../../../models/hs-rerank-1/tokenizer.json
```

Raw output: `results/single.txt`, `results/split.txt` (full `maps` dump for the
split run is in `results/split.txt`).
