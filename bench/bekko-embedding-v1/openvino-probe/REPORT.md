# bekko-a25m — OpenVINO IR on its native runtime (2026-11-16)

Answers one question: **do results change when the IR runs on OpenVINO instead of ONNX on
ORT?** Short answer: **no** — at the vector level and at the rank level the two runtimes are
the same model. And the speed story is much smaller than the card implies *on this box*.

Prev lane (`bench/bekko-embedding-v1/REPORT.md`) verdict was "quality-verified, runtime-wrong,
6.1× hiding in OpenVINO". That verdict's precondition is now tested and **does not reproduce
on this hardware**: OpenVINO buys **1.2–1.8×**, not 6.1×. The 6.1× was a Ryzen 9 7950X figure
(upstream README line 317: "about 6.1x faster than ONNX Runtime on a Ryzen 9 7950X and 1.9x
faster on a Raspberry Pi 5"). This box is neither. The "wrong runtime" claim survives
qualitatively (OV is genuinely faster at every shape); the magnitude does not.

## Artifact

`openvino/openvino_model.xml` + `.bin`, the author's blessed fastest-CPU artifact
(README line 656), never tested by us before now.

| file | bytes | sha256 |
|---|---|---|
| `openvino_model.xml` | 489,025 | `29ca51ef30430408d503dd494c31daf8c9f74e03c64c992f559142254fc356c4` |
| `openvino_model.bin` | 199,050,084 | `681376c9649f9bec865afe3121c279611ec4d3a1d7d0effbb90edc2bf52e740a` |

Both match HF's `x-linked-etag`; appended to `models/bekko-a25m/SHA256SUMS` (tracked file).
Signature: `input_ids` `[?,?]` i64, `attention_mask` `[?,?]` i64 → `last_hidden_state`
`[?,?,384]` f32 — same contract as the ONNX export, so the harness port is a one-line swap.
Runtime: OpenVINO **2026.4.1**, CPU plugin, `inference_num_threads=6`, `num_streams=1`,
hyper-threading off. Reference side: ORT **1.27.0**, intra=6/inter=1, unmodified
`gate-results/bigate_lib.py`. One runtime per process (AGENTS.md OOM rule) — vectors dumped to
`.npy`, compared offline. Box headroom during the runs: 2.0–2.9 GB available.

## Numerics — the runtimes agree

20 fixed texts (10 short 51–106 tok, 5 mid 700–701 tok, 5 long 2100–2802 tok where 5/5
truncate at 2048) embedded **one at a time** on both runtimes, so batch composition cannot
confound. All vectors L2-normalised before comparison.

| bucket | n | min cos | mean cos |
|---|---|---|---|
| short | 10 | 0.99999988 | 0.99999999 |
| mid | 5 | 1.00000000 | 1.00000000 |
| long (2 truncated) | 5 | 1.00000000 | 1.00000000 |
| **all** | **20** | **0.99999988** | **1.00000000** |

`n_below_0.9999 = 0/20`. Probe-stratum docs (50) and queries (50): doc cos min 0.99999994,
query cos min 0.99999982.

Sanity case reproduces the committed reference **exactly on both runtimes**:
"how to rotate aws credentials" → AWS doc **0.6760**, cooking-roux distractor **0.1720**,
third AWS doc **0.7013** (REPORT.md reference 0.68/0.15/0.70). Per-doc cross-runtime cos
1.00000000.

**They are not bit-identical, and it does not matter.** Max |Δ| per component is 2.235e-7
(probe queries 2.570e-7) ≈ 2 float32 eps, mean |Δ| 4.0e-8 — ordinary reassociation in two
different SIMD kernels. Because egr stores vectors as int8 with per-dim scales
(SPEC §2, `vectors.bin`), I re-quantised both dumps with that scheme: **1 differing int8 cell
of 46,080** (a rounding-boundary flip in one probe query), 0/7,680 and 0/19,200 for the
texts and docs. At egr's actual storage precision the two runtimes are the same embedding.

## Rank level — zero changes (the poison class is clean)

Probe stratum, n=50 (pool-A subsets, 110-word slices, mean pool + cosine, identical loading
path to `run_bigate.py`).

| diff | n | best_rank changed | top1 changed | rec@10 changed |
|---|---|---|---|---|
| OV vs committed ONNX ranks | 50 | 0 | 0 | 0 |
| OV vs ONNX re-measured today | 50 | 0 | 0 | 0 |
| ONNX today vs committed | 50 | 0 | 0 | 0 |

Not one near-tie reordered across 50 queries with 25-candidate pools. Metrics identical to
`metrics_gate.json`'s `bekko|probe`: top1 0.625, top3 0.792, rec@10 0.979, MRR 0.732 (n=48
scored). So an embedding store built with either runtime is interchangeable with the other.

## Latency — 1.2–1.8×, not 6.1×

Both runtimes measured **in this session**, one shape per process (ru_maxrss is process-wide,
so share a process and every shape reports shape 5's peak). Median of 3 reps after a warm
call; synthetic ids identical to the committed harness (`smoke.py`). 6 threads both sides.

| shape | OV ms | ORT ms (today) | speedup | ORT ms (committed) | OV vs committed | OV µs/tok | ORT µs/tok | OV peak RSS |
|---|---|---|---|---|---|---|---|---|
| 28×160 | **598.1** | 763.2 | 1.28× | 774 | 1.29× | 133.5 | 170.4 | **840 MB** |
| 32×128 | **539.6** | 648.4 | 1.20× | 663 | 1.23× | 131.7 | 158.3 | **823 MB** |
| 32×512 | **2857.3** | 4829.1 | 1.69× | 4930 | 1.73× | 174.4 | 294.7 | **1777 MB** |
| 8×700 | **915.7** | 1502.5 | 1.64× | 1158 | 1.26× | 163.5 | 268.3 | **990 MB** |
| 32×700 | **4194.2** | 7628.7 | 1.82× | 8107 | 1.93× | 187.2 | 340.6 | **2137 MB** |

Geomean speedup **1.51×**, range 1.20–1.82×. Model load: OV 1.04–1.07 s vs ORT 1.01–1.44 s
(OV compiles the IR at load; no win there either).

**Threads are not the explanation.** 8 and 12 threads change nothing: 32×700 = 4269.5 ms @8,
4152.5 ms @12, 4194.2 ms @6; 28×160 = 599.8/598.6/598.1 ms. Flat across 6→12 threads = the
box is **memory-bandwidth bound**, not thread-starved, so no `num_streams`/thread tuning
recovers 6.1×.

**Peak RSS is against OpenVINO here.** OV holds 823 MB–2137 MB against ORT's 618–2385 MB —
OV is better at 32×512 and 32×700, worse at the small shapes (its arena is allocated up front:
624 MB right after load for a 199 MB model, vs ORT's 444 MB). At 32×700 OV saves both time
(1.82×) and memory (2137 vs 2385 MB). Under AGENTS.md's "RSS is constant, not multiplicative"
daemon model this is the wrong axis to optimise, but it is worth recording that OpenVINO's
memory floor is ~180 MB above ORT's at idle.

Per-token cost still grows with L on OV (131.7 µs/tok at L=128 → 187.2 at L=700), i.e. still
not flat — the quadratic attention signature the parent REPORT diagnosed on ORT is present on
OV too, just cheaper. The IR does contain `ScaledDotProductAttention` (13 = one per layer),
which lets the CPU plugin pick a fused kernel; it does **not** contain a banded/masked-window
op, so "sliding window is O(n)" remains untrue on this artifact as well. That is consistent
with the measured 1.5×, not 6.1×: a faster attention kernel, not an algorithmic change.

## CoREB re-score: not run — and why that is the correct outcome

The dispatch's gate was *min cosine < 0.9999 **OR** speedup > 3×*. Measured: min cosine
**0.99999988** (fails the first), max speedup **1.82×** (fails the second). Neither fires,
so CoREB T2C was **not** re-scored. Re-scoring would be measuring the same model twice:
with 0/50 rank changes on the probe stratum and 1/46,080 int8 cells differing, the expected
delta on 1123 queries is exactly zero, and re-running would burn a model load plus minutes of
CPU to confirm a known result. Reference rows stand: bekko-ONNX 0.3993 / 0.5691, f2llm
0.4450 / 0.6614 (committed f2llm reference reused, never re-run).

## Verification (self-checked, not self-confirmed)

`verify.py` re-derives three numbers with code sharing no logic with the harness:

1. **Pool 0 rank by hand** — explicit float64 pairwise cosine over all 25 union slots, no
   `argsort`. Hand rank **5** (slot 0 @ 0.225583, behind slot 31 @ 0.262552) = committed 5 =
   harness 5. PASS.
2. **One text's runtime cosine in float64 from raw rows** — 1.0000000000 vs compare.json's
   0.9999999404. The gap is float32 accumulation, which is what the whole "not bit-identical"
   finding is: PASS.
3. **Probe metrics OV vs committed** — identical to 3 dp on all four metrics, and to
   `metrics_gate.json`. PASS.

## Deviations and what was NOT measured

- **First `make_texts.py` pass was wrong and was thrown away**: char-slice constants produced a
  1153-token "~700" bucket and 2-token "long" texts. Rebuilt with a token-count binary search;
  the on-disk `texts.json` is the corrected one (700/2100–2802 tok, verified by re-tokenising).
- **Not measured: fp16 and fp32 IR variants** (`*_not_default` / `*_not_recommended` upstream,
  explicitly not deployment choices). Only the default IR.
- **Not measured: native 8192-token context.** `bigate_lib` truncates to 2048 everywhere (the
  shared harness's limit, f2llm's natural max). bekko's selling point is long context, so the
  ≥2048 regime — where OV's advantage would be largest if it has a real windowed kernel — is
  untested. That is the one place a 6.1×-class number could still live on this box.
- **Not measured: cosqa / soqa strata** (rank level). Probe n=50 was the specified gate and it
  already showed 0/50 changes; the other two strata would have to disagree with their own
  committed ranks to say anything new.
- **Not measured: real text latency.** Latency uses synthetic ids (matching the committed
  baselines) to isolate the runtime; tokenisation is excluded from both sides.
- **No egr binary path**: egr ships rust-ORT with no OpenVINO backend. These numbers are
  python-runtime numbers, so the deployment question ("could egr use OV?") is a
  static-binary/runtime-contract decision, untouched by this probe.
- Box was under desktop load throughout (5.4–6.0 GB used, 2.0–2.9 GB available); both runtimes
  measured in the same conditions, so the *ratio* is sound, absolute ms are ~1–5% pessimistic
  vs the committed 774/8107 baselines (which I reproduced at 763/7629).

## Verdict

**Numerics: interchangeable.** Min cross-runtime cosine 0.99999988 (float32 noise; 1 int8 cell
in 46,080), 0/50 probe rank changes, identical sanity sims. The OpenVINO IR is the same model,
not a re-quantised one — no "which artifact did you index with?" hazard.

**Speed: real but modest — 1.51× geomean, 1.82× best, memory-bandwidth bound.** The card's
6.1× is a 7950X number and does not transfer to this 6-core box; 1.9× is the Pi-class number
and is closer to what we see. This **does not** make bekko an index-seat challenger on our
stack (egr has no OpenVINO backend; 1.5× does not close the gap to f2llm's shipped arm64/int8
kernels, and it does not address the 2048-token truncation). Watchlist entry unchanged except
that the reason is now measured rather than assumed: *re-enters if a banded-attention export
appears, or if a ≥2048-token OV measurement shows the long-context regime actually scales.*

## Artifacts (this directory)

| file | what |
|---|---|
| `emb_lib.py` | `BekkoOV` (this IR) + `get("ov"\|"ort")`; imports `bigate_lib`'s pad/pool/L2 untouched |
| `make_texts.py` | builds `texts.json` — 20 texts + sanity case, deterministic from committed probe chunks |
| `dump_emb.py` | one runtime → `.npy` (sanity, 20 texts, 50 probe docs, 50 probe queries) |
| `compare.py` | offline numerics + rank diff → `compare.json` |
| `latency.py`, `latency_sweep.sh` | per-shape timing, one shape per process → `latency.jsonl`, `latency_threads.jsonl` |
| `verify.py` | three independent hand-checks |
| `vectors/` | the committed `.npy` dumps (396 KB) — comparison re-derivable without the 199 MB weights |

Reproduce:

```bash
cd bench/bekko-embedding-v1/openvino-probe
PY=/tmp/opencode/bekko-ov-venv/bin/python          # openvino 2026.4.1, numpy 2.5.0, tokenizers 0.23.3
env -u ORT_DYLIB_PATH $PY dump_emb.py --runtime ov  --out vectors/ov    # process 1
env -u ORT_DYLIB_PATH $PY dump_emb.py --runtime ort --out vectors/ort   # process 2
env -u ORT_DYLIB_PATH $PY compare.py --ov vectors/ov --ort vectors/ort
env -u ORT_DYLIB_PATH $PY verify.py
timeout 1800 ./latency_sweep.sh
```
