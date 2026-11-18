# embeddinggemma-2 on the RX 580 — measured evidence

Every number here came from this machine (`i5-12400F`, RX 580 / gfx803, 7.8 GB RAM).
Artifacts are the raw `--json` output and stderr from the runs that produced them, staged
here per rule #3144 (`/tmp` and `/media/ray/data/scratch` get wiped, measurements do not).

The model is the 542 MB text tower (`jayyun98/embeddinggemma-2-text-270m`, BF16,
`max_absolute_difference: 0.0` vs `google/embeddinggemma-2@914f7f8`), loaded by
`src/infer/gemma2_rt.rs` and run through burn's Vulkan backend.

## The headline

| | tok/s | notes |
|---|---|---|
| ORT int8 (ships today) | 1,013 | CPU, 6 cores |
| **burn/Vulkan full arm** | **2,370** | 32×160, 2.34×, VmHWM 1,078 MB |
| burn/Vulkan at quick's real shape | **2,665** | 28×160 |

Numerics are identical, not merely close: cosine `0.99999999999945` against ORT int8 on
real 256-d output vectors, max |diff| 2.010e-07.

## Four-arm feature attribution (`bench4-*`)

The features are split so each lever is attributable. `burn/fusion` is deliberately OFF
the baseline, so the "unfused" arm is genuinely unfused.

| shape | baseline | fusion-only | autotune-only | full |
|---|---|---|---|---|
| 32×160 (quick) | 1,814 | 1,785 (−2%) | 2,312 (+27%) | 2,370 (+31%) |
| 32×700 | 895 | 921 (+3%) | 1,691 (+89%) | 1,804 (+102%) |
| 8×700 | 892 | 923 (+3%) | 1,694 (+90%) | 1,811 (+103%) |

**Autotune is the entire win. Fusion is inside noise.** The 1.7–1.9× an earlier two-arm
test attributed to fusion was autotune wearing fusion's name.

Binary sizes are monotone across arms (139.9 / 143.0 / 149.6 / 157.1 MB), which is
independent proof the feature matrix is real and not a cosmetic Cargo edit.

## Row scaling (`sweep-rows.log`, seq fixed at 160)

| rows | ms | tok/s | ms/row |
|---|---|---|---|
| 16 | 1,090 | 2,348.6 | 68.12 |
| **28** (quick's real shape) | 1,681 | **2,665.1** | 60.04 |
| 32 | 1,868 | 2,740.9 | 58.38 |
| 64 | 3,718 | 2,754.2 | 58.09 |
| 128 | 7,409 | 2,764.2 | 57.88 |

Throughput saturates at 32 rows; ms/row is flat at 57.9–58.4 from 32 upward. That is the
**compute-bound** signature. quick's 28 rows already sits at 97% of peak, so there is no
batching win available on that path.

## Sequence scaling (`sweep-seq.log`, rows fixed at 32)

| seq | tok/s | vs 160 |
|---|---|---|
| 160 | 2,770.6 | 1.000 |
| 320 | 2,673.6 | 0.965 |
| 512 | 2,179.0 | 0.786 |
| 700 (index chunk size) | 1,838.2 | 0.663 |

Monotonic degradation, which points at the four GLOBAL full-attention layers (5/11/17/23
at head_dim 512, MQA) rather than the twenty windowed ones.

Noise check: `32:160` appears in both sweeps at 2,740.9 and 2,770.6 — 1.08% apart, inside
the pre-registered 3% threshold, so both tables stand.

## GQA A/B (`gqa-*`)

`EGR_GEMMA_GQA=grouped` vs the default `expand`: **bitwise identical** (cosine
1.000000000000000, max |diff| 0.000e+00) and +0.6% throughput — noise. The
`expanding KV heads x2` log line costs nothing, because burn materialises the expanded
heads as a view rather than duplicating KV traffic. Closed: available, not better.

## Attention budget (`budget-*`)

`EGR_ATTENTION_UNITS` bounds `rows × max_len²` and defaults to 1e6 (`src/infer/mod.rs:317`,
`src/embedder.rs:242`). Rows per bucket = `floor(budget / seq²)`.

| budget | 32×700 result |
|---|---|
| 1e6 (default) | **2,034 tok/s** — completes |
| 64e6 | **GPU hang**, no result |
| 5e8 | **GPU hang**, no result |

`budget-1m.log` also carries the decisive measurement: `1:700` = 2,052.8 tok/s and
`32:700` = 2,034.1 — 0.9% apart, proving a 32-row bucket performs identically to a 1-row
bucket at 700 tokens, i.e. batching buys almost nothing there.

The two raised-budget runs hung the GPU with `ring gfx timeout` → full reset → `VRAM is
lost due to GPU reset!`, which took the desktop down with it. VRAM reached 7,130 MB of
8,192 on a card that also drives the display. **Do not raise the global default**; the
cap is sized for ORT's arena and burn's memory is flat (VmHWM 1,079 MB at both 32×160 and
32×700), but a 700-token bucket at high row counts still materialises ~251 MB per global
layer of score buffer.

## Manual GPU clock mode (reverted, `manual-bench*`)

`performance_level=manual` + COMPUTE + all `power_states` enabled was tested properly.
It scales correctly (state 7 under load, state 1 idle) but buys nothing and costs idle
power: idle 14.2 W vs auto's 7.1 W, load mean 97.9 W vs 85.9 W, throughput 2,666.7 vs
2,665.1 at 28×160. **Reverted to `auto`.** The anti-thrash fix that did work was clearing
LACT's applied state — desktop mean sclk fell 1,016 → 671 MHz with 0% time in the high
band.

## Null tests (`nulltest-*`)

Fused vs unfused at the same commit, same shapes: cosine `0.99999999999945`, identical
numerics. Fusion changes launch count, not results.

## What is not here

- No weights. `models/` is gitignored except `SHA256SUMS`.
- No compiled `.bpk`. Those are 190 MB and GitHub rejects them.
- No filename-encodable lie: every artifact above is the run's own output, and the
  commands that produced them are recorded in `docs/ADR-001-burn-gpu.md`.
