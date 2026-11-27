# f2llm-80M on burn/Vulkan — throughput and the four gates

**Verdict: the GPU embedder is worth having for `index`, not for `search`.**
Burn-f32 on the RX 580 embeds batched chunks at **22.4 chunks/s** where the
shipped ort-int8 arm does **6.73** on the same box and harness — **3.3x** — while
using **413 MB** of host RSS against ort's **1,097 MB**. That 3.3x is a
uniform-length ceiling: on the shipped path (`probe/corpus`, mixed chunk
lengths) the margin is **2.7x** warm, 32.74 against 11.97 chunks/s. A single
query is the opposite: burn pays a ~40 ms launch-latency floor at batch 1 and
ort answers in 20 ms. The path is compute-bound from ~8 rows up, not
dispatch-bound.

Measured 2026-11-26/27 on the RX 580 (RADV POLARIS10), `--profile iterate`,
worktree `bench/f2llm-gpu` of `f249bd2`. f32 only: the card reports
`shaderFloat16 = false`, so bf16/fp16 compute is not an option and the port
widens BF16 weights to f32 at load (exact — a bit shift).

## What the `egr-gpu` daemon does with RAM and CPU while the GPU "sits idle"

Short answer: **it does not sit idle while a page is in flight.** Sampling the
driver's own counter (`/sys/class/drm/card*/device/gpu_busy_percent`) every
50 ms says the card is **96.1-99.0% busy (mean) and 100% at peak** for both a
4-row and a 16-row page. The low number a human sees is the daemon *between*
requests (baseline 0%) and a monitor window that averages a 300 ms burst.

The host cost around the card is real but small. Stage clocks come from
`f2llm-bench stages` (`EGR_BURN_STAGES=1`; `BurnModel::embed` prints them).
Rows are real `probe/corpus` chunks, `max_len` 649:

| stage | batch 4 (steady) | batch 16 | where it happens |
|---|---:|---:|---|
| tokenisation | 2.4-2.9 ms | 1.6-2.0 ms | harness `Tokenizer::encode_batch`, Rust `tokenizers`, outside `embed` |
| ids/mask build | 0.02 ms | 0.05 ms | `burn_rt.rs` `BurnModel::embed` (host `Vec`s) |
| H2D upload | 0.11 ms | 0.22 ms | `Tensor::from_data` for ids + mask |
| forward (dispatch) | 10-12 ms | 51-214 ms | `Qwen3Model::forward` returns before the card has finished |
| readback (wait + D2H) | 276-288 ms | 923-1057 ms | `hidden.try_into_vec_as::<f32>()` — **this is where the queued forward is awaited** |
| pool + finite check | 0.01 ms | 0.02 ms | last-token slice, `HIDDEN` floats per row |
| **page total** | **296-302 ms** | **1108-1157 ms** | |
| **GPU busy (mean / peak)** | **96.1-99.0% / 100%** | **95.7-98.3% / 100%** | driver `gpu_busy_percent` |

The `forward`/`readback` split is an enqueue-vs-wait split, not compute-vs-copy.
Burn dispatches the graph and returns; `try_into_vec_as` allocates the host
buffer and blocks until the card has run the graph, so ~285 ms of the 296 ms
page is *the card working while the host waits*. The host is not doing the
model's work.

### RSS composition

| point | RSS MB | what the increment is |
|---|---:|---|
| process start | 21-22 | bare harness |
| tokenizer loaded | 114 | +92-93: `tokenizer.json` for the 151,936-token vocabulary (`f2llm_bench::open_tokenizer`) |
| model loaded | 284-285 | +170: cubecl/wgpu/RADV host state (device, queue, descriptor pools, compiled kernels, command buffers) — **not the weights** |
| after first 4-row page | 278-282 | flat: the 3.3 MB readback `Vec` is freed per call |
| after 10 × 4-row pages | 278-282 | flat: no per-page leak |
| after one 16-row page | 291-295 | +13.3 MB: that page's readback `Vec` (16×649×320×4), retained by the allocator, not by us |
| **`VmHWM`** | **468-469** | +184 over post-load: the loader's **transient** f32 staging buffer (`safetensors.rs:200`, `vec![0f32; rows*cols]`) — 151936×320×4 = 194.5 MB for the embedding table, dropped after upload |

VRAM tells the other half: 703 MB after load (f32 weights + the cubecl pool),
642 MB after ten 4-row pages (pool reuse), 1,284 MB after the 16-row page (the
pool grows for the larger readback). So the weights are on the card, the
resident host bytes are the tokenizer plus driver bookkeeping, and nothing in
the per-page path grows RSS.

### CPU while the card runs

Not tokenisation (1.6-2.9 ms, <1%), not widening (load-time only — the 184 MB
transient), not the PCIe copy (0.1-0.2 ms). What a profiler shows during a page
is cubecl's client thread submitting ops and polling the compute channel plus
the D2H copy, while the card is busy. The observed CPU share is therefore the
*driver's* client thread, not model arithmetic and not a host bottleneck.

### Is this expected, or wasteful?

- **The RAM and CPU pattern is expected** for an 80M-parameter model (31M of
  them non-embedding) on this stack: weights in VRAM, tokenizer + driver state
  resident, host work <1% of a page.
- **The "card finishes in microseconds" hypothesis is false here.** The card is
  the bottleneck: 96-99% busy. A 4-row, 649-token page takes ~296 ms, which is
  ~1.1 TFLOP/s effective against the RX 580's ~6 TFLOP/s fp32 peak. That gap is
  the hand-written per-op forward, not host staging — the place to look if
  throughput matters.
- **Batch 16 is not 2.7× batch 4 at this shape.** 16 rows cost 1,108-1,157 ms
  against 4 × 296 = 1,184 ms, i.e. ~1.04× per row (14.4 vs 13.5 chunks/s). The
  2.7× figure is batch-1 vs batched at short sequences (40 ms floor at 1×160
  against 13.75 ms/row at 8×160), not 4→16 at 649 tokens.

Method: `EGR_MODELS_DIR=models f2llm-bench stages --json`, plus the
`[burn-stages]` stderr lines. The kernel exposes no `drm-engine-*` counters
(`/proc/<pid>/fdinfo` on a live amdgpu client shows only memory counters), so
the card's busy share is the driver's sysfs percentage, sampled at 50 ms.

## Shipped path (2026-11-27)

Same daemon, `probe/corpus` (50 chunks), `index --json`; these are the numbers
the shipped path is judged by (banked by Ray on the shipped binary):

| arm | embed ms (warm) | chunks/s |
|---|---:|---:|
| ORT int8 (CPU) | 4,178 | 11.97 |
| burn/Vulkan | **1,527** | **32.74** |

**2.74×**, and an independent run of the same commands here measured burn
1,554 ms / 32.18 against ort 4,321 ms / 11.57 (2.78×), so the margin is stable
to ~1.5%. Host RSS at batch: burn **413 MB**, ort **1,097 MB**.

Cold daemon (same commands, daemon restarted): ORT **5,203 ms**, burn
**6,925 ms**. Burn's larger cold figure is **model load**, not throughput — the
daemon log decomposes it as `loaded embedder ... session 1,076 ms + tokenizer
338 ms` for burn against `session 4,773 ms + tokenizer 376 ms` for ORT on this
box. `timings_ms.embed` includes that load on a cold daemon, which is why a
cold ratio reads as a regression; measure warm, and never quote `embed` from a
cold daemon as throughput.

A 688-chunk tree (`crates/egr-core/src` copied to `/tmp`, fresh index per arm,
never the repo tree in place): burn warm **40.4 s / 17.03 chunks/s**, burn cold
51.8 s (load included), ort warm **103.7 s / 6.63 chunks/s**, ort cold 124.5 s.
The burn/ort margin is **2.57×** warm on this shape; absolute throughput is
lower than the 50-chunk corpus because Rust chunks are longer and this port's
cost tracks sequence length. (The first ort tree run at 124.5 s also carried
its 5.1 s session load and per-shape warmup; the warm run is the number to
compare.)

**The earlier 3.1× was a uniform-length ceiling.** The sweep's 3.1× came from
`8×460` with every row the same length, which removes padding waste; the
shipped path draws mixed lengths from the chunker, pads to the longest row per
batch, and measures **2.7-2.8×** warm on `probe/corpus`. Quote 2.7×.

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
# The RAM/CPU explanation at the top of this file:
env -u ORT_DYLIB_PATH $B stages --json                 > bench/f2llm-gpu/stages.json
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
not from a GPU profiler — the later `stages` run adds the driver's own
`gpu_busy_percent` (96-99% mean), which is stronger evidence than the shape
inference alone.

The old rough edge at `burn_rt.rs:220` is **fixed** (2026-11-27): the readback
uses `try_into_vec_as` and the shape is refused by `output_bytes` above 1 GiB
before anything is allocated, so an oversized forward returns `Err` instead of
aborting the daemon. The pure guard test runs in `cargo test`; the end-to-end
version is `#[ignore]`d because it needs the 160 MB safetensors and a Vulkan
adapter.
