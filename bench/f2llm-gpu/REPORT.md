# f2llm-80M on burn/Vulkan — throughput and the four gates

**Verdict: the GPU embedder is worth having for `index`, not for `search`.**
Burn-f32 on the RX 580 embeds batched chunks at **22.4 chunks/s** where the
shipped ort-int8 arm does **6.73** on the same box and harness — **3.3x** — while
using **413 MB** of host RSS against ort's **1,097 MB**. A single query is the
opposite: burn pays a ~40 ms launch-latency floor at batch 1 and ort answers in
20 ms. The path is compute-bound from ~8 rows up, not dispatch-bound.

Measured 2026-11-26/27 on the RX 580 (RADV POLARIS10), `--profile iterate`,
worktree `bench/f2llm-gpu` of `f249bd2`. f32 only: the card reports
`shaderFloat16 = false`, so bf16/fp16 compute is not an option and the port
widens BF16 weights to f32 at load (exact — a bit shift).

## The contradiction this lane found first

`crates/egr-gpu/src/burn_rt.rs` **already contains the hand-written Qwen3 port**
the brief asked for: it reads `model.safetensors` directly, widens BF16 to f32,
implements GQA-2, per-head q/k norms, RoPE-theta-1e6, SwiGLU, and last-token
pooling at `[row, len-1]`. It was gated on 2026-11-17 against an independent
numpy f32 reference at **0.9999999** (`bench/f2llm-burn/README.md`).

So this lane did **not** write a second model. It added a measurement harness
(`crates/egr-gpu/src/f2llm_bench.rs` + the `f2llm-bench` bin) that drives the
existing port, and produced the numbers below. Duplicating the forward would
have violated the repo's one-implementation rule and the 35 KB cap; the brief's
"new module" is the harness, which is new.

## Gates, in the brief's order

Probe corpus yields **50 chunks** from 42 files (28.9 KB of text), not ~200 —
that is all `probe/corpus` contains, so gate 2 is n=50.

| # | gate | result |
|---|---|---|
| 1 | same text alone vs inside a padded 32-row batch | **min cosine 0.9999997** (1−cos = 3.0e−7), max abs 2.28e−5, 8/8 targets strictly padded, target row moved 0→21 across reps |
| 2 | burn-f32 vs shipped ort int8, 50 chunks | **min 0.9199, p10 0.9307, median 0.9518, mean 0.9500** |
| 3 | top-10 ranking, 50 queries | **3/50 sets identical; overlap mean 8.48/10, min 7/10; 0/50 order-identical** |
| 4 | two identical forwards | **bit-identical**, 32 rows |

**Gate 2 is quantisation, not a port bug.** The ONNX export is int8 with
*dynamic activation* quantisation, which measures 0.937 against its own f32
reference; burn-f32 is the more accurate arm. The banked `quant_probe.py`
decomposition (weight-only int8 = 0.999, dynamic activations = 0.944) is the
explanation, and the prior lane's numpy gate put burn at 0.9999999 of f32.

**Gate 1's 2.28e-5 absolute difference is tiling, not masking.** A padded batch
forces a different kernel shape, so the reduction order inside a row changes;
the cosine is 3.0e-7 from 1, inside the 1e-6 bar. The gate's job — catching a
mask/pooling bug — is done by the *strictly padded* reps (pad_len 232 vs target
lengths below it) and the moving row index.

**Gate 3 names every swap; the distribution is in `gates.json`.** 47 queries
lose 1–3 chunks out of 10 (25 queries at 9/10, 15 at 8/10, 7 at 7/10); the
other 3 keep the same 10 in a different order. There is no query where the two
arms disagree about the *file* set by more than 3 of 10. That is the shape 0.95
cosine predicts on a 50-chunk corpus where adjacent ranks are near-ties:
agreement in the head, swaps at the tail.
`expected` in `queries.tsv` is `quick`'s answer (BM25 + static + hs1), not
f2llm's, so the expected path missing from the top-10 is not a gate failure —
it is the 80M embedder on paraphrase (identifier queries like
`access_token refresh_token` are BM25 work).

## Throughput

Best of 3 timed forwards after one discarded per-shape warmup (`warm_ms` is
that discarded forward — CubeCL specialises kernels per `(batch, seq)`, so it
is not steady state and is reported rather than hidden). VRAM is this process's
own `drm-total-vram` from `/proc/self/fdinfo`, sampled at 100 ms; peak is across
the whole burn sweep.

Run-to-run the best-of-3 moves 5–8% on this box: `ort 8×460` measured 1,188 ms
here and 1,290 ms in an earlier identical run, `burn 1×160` 37–40 ms. Every
number below is one committed JSON (`bench-burn.json`, `bench-ort.json`), not a
splice; treat the last digit as noise.

### burn-f32, Vulkan

| shape | warm_ms | best ms | median ms | tok/s | chunks/s | VRAM MB |
|---|---|---|---|---|---|---|
| 1×160 | 1,660 | 40 | 40 | 4,000 | 25.0 | 448 |
| 8×160 | 692 | 110 | 114 | 11,636 | 72.7 | 455 |
| 32×160 | 1,127 | 410 | 412 | 12,488 | 78.1 | 643 |
| 64×160 | 794 | 787 | 788 | 13,011 | 81.3 | 1,020 |
| 8×500 | 1,567 | 383 | 383 | 10,444 | 20.9 | 1,021 |
| 32×500 | 1,639 | 1,411 | 1,413 | 11,340 | 22.7 | 1,933 |
| 64×500 | 2,768 | 2,779 | 2,783 | 11,515 | 23.0 | 3,403 |
| 8×640 | 1,005 | 539 | 540 | 9,499 | 14.8 | 3,403 |
| **8×460** | 638 | **357** | 358 | **10,308** | **22.4** | 3,403 |

Peak VRAM across the sweep **4,873 MB**; host `VmHWM` **413 MB**; model load
**424 ms** warm-cache. The per-shape VRAM column is the cubecl pool's retained
high-water, not that shape's isolated footprint — it never falls after 64×500,
which is why the last three rows read 3,403.

### ort int8 (CPU), same harness

| shape | warm_ms | best ms | median ms | tok/s | chunks/s |
|---|---|---|---|---|---|
| 1×160 | 18 | 20 | 20 | 8,000 | 50.0 |
| 8×160 | 249 | 233 | 236 | 5,494 | 34.3 |
| 32×160 | 1,257 | 1,261 | 1,265 | 4,060 | 25.4 |
| **8×460** | 1,194 | **1,188** | 1,190 | **3,098** | **6.73** |
| 8×500 | 1,338 | 1,303 | 1,304 | 3,070 | 6.14 |

`VmHWM` **1,097 MB**, no VRAM, load 269 ms. ORT was **not** run at 32×500 or
64×500: the sentinel killed it at the 2.2 GB system-RAM floor (it needed more
than ~2.9 GB, i.e. more than the box has spare). Not retried.

## Is the path dispatch-bound?

**No, above ~8 rows.** Equal-token comparison:

| 5,120 tokens | ms | tok/s |
|---|---|---|
| 32×160 | 410 | 12,488 |
| 8×640 | 539 | 9,499 |

If per-launch overhead dominated, the long-sequence/small-batch shape would
win. The short-sequence/big-batch shape wins by 31%, so the GPU is doing
arithmetic, not waiting on the queue.

**But batch 1 is launch-bound.** At seq 160, throughput rises 3.3x from one row
(4,000 tok/s) to 64 rows (13,011), and one 160-token forward costs 40 ms — twice
ort's 20 ms for the same single row on six cores. That floor is why
single-query `search` should stay on ort and batched `index` should move to the
GPU.

## The comparison the brief asks for: ~460 tokens

| arm | tok/s | chunks/s | vs brief's banked ort (7.15 chunks/s) |
|---|---|---|---|
| burn-f32 8×460 | 10,308 | 22.4 | 3.1x |
| ort int8 8×460 (measured here) | 3,098 | 6.73 | 0.94x |

The brief's banked ort number was 7.15 chunks/s / 3,319 tok/s; this box measured
6.73 / 3,098 with the same binary path, and 6.20 / 2,853 in an earlier run, so
the banked figure is within the noise of a contended machine rather than
optimistic. Against either, burn-f32 is **3.1–3.3x** faster per chunk.
(460 tokens is the brief's mapping from ~1,800 chars; the sweep uses the token
count directly, which is the honest unit for tok/s.)

## Caveats and cost

- **VRAM is the new resource.** 448 MB at small batch, **4.9 GB peak** at the
  64×500 probe on an 8 GB card with ~555 MB held by the desktop. The shipped
  `embed_all` budget (1M attention units) never reaches those shapes, so the
  production path stays near 0.5–1 GB; the 4.9 GB is the sweep's extreme and
  must not be quoted as the cost of an index run.
- **Host RAM moves the other way.** 413 MB RSS vs ort's 1,097 MB.
- **Cold start is not free.** The first run on this box took **17,856 ms** to
  load and **24,141 ms** on its first forward: device init, then SPIR-V kernel
  compilation into `~/.cache/egr/cubecl`. Once that cache was warm, load fell to
  0.3–5.3 s across runs (contention-dependent) and the first 1×160 forward to
  65–735 ms. The 17.9 s is a one-time cost per box, not per process — but it is
  a real first-run cost for any "just try it" path.
- The 320 MB of f32 weights (160 MB bf16 widened) are uploaded to VRAM at load;
  that upload is most of the warm load time.

## Exact commands

```bash
cd /media/ray/data/scratch/egr-f2gpu
env -u ORT_DYLIB_PATH CARGO_BUILD_JOBS=2 cargo check -p egr-gpu --all-targets   # zero warnings
env -u ORT_DYLIB_PATH CARGO_BUILD_JOBS=2 cargo build --profile iterate --workspace

B=/media/ray/data/scratch/egr-target/iterate/f2llm-bench
env -u ORT_DYLIB_PATH $B gates --json                 > bench/f2llm-gpu/gates.json
env -u ORT_DYLIB_PATH $B bench --arm burn --json      > bench/f2llm-gpu/bench-burn.json
env -u ORT_DYLIB_PATH $B bench --arm ort \
    --shapes 1:160,8:160,32:160,8:460,8:500 --json    > bench/f2llm-gpu/bench-ort.json
```

The sweep itself ran under `bench/tools/sentinel.py --ceiling-ram 2200`
(`--ceiling-vram 7000` for burn). Raw outputs are committed beside this file:
`gates.json` (with all 47 named swaps), `bench-burn.json`, `bench-ort.json`.

## What I could not verify

I did not run `cargo test` (the 2 GB test binary does not fit the current box),
so the harness is verified by `cargo check --all-targets` with zero warnings and
by hand: each mode was run to completion, gate 1's padding was asserted
per-rep, and the 460-token row is the same shape in both arms. ORT was not
measured above 8×500 — the sentinel killed the 32×500 run at the 2.2 GB system
floor and, per the repo rule, I did not retry. The cold-start figures are from
the one first-ever run before the tune cache existed; they cannot be reproduced
without clearing `~/.cache/egr/cubecl`, which is shared with other lanes, so
treat 17.9 s as a recorded observation rather than a repeatable benchmark. The
"compute-bound vs dispatch-bound" verdict is inferred from the shape comparison,
not from a GPU profiler. Finally, `burn_rt.rs:220` uses `.into_data()`, so a
VRAM-exhausted forward **panics** (`can't allocate buffer of size: 2362318848`,
observed while the harness still padded to ~1,050 tokens) rather than returning
an error — loud, so not a silent failure, but a rough edge the daemon would
inherit on an 8 GB card with a full desktop.
