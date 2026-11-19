# Rust locator numerics gate — PASS

Gate: `cosine >= 0.999999` between the Rust loader and the python-verified walk
(`bench/window-locator/potion_static.py`, itself validated against ORT at cosine
1.000000000). Reproduce with:

```bash
python3 bench/locator-rust/ref.py                      # regenerate references
timeout 900 env -u ORT_DYLIB_PATH cargo test --release locator_ -- --nocapture
```

Artifact: `models/potion/model_int8.onnx`, SHA256-pinned by `models/potion/SHA256SUMS`.

| check | n | result | gate | verdict |
|---|---:|---|---|---|
| table rows, dequant + L2-normalize | 100 | **max abs diff 5.66e-7** | < 1e-5 | PASS |
| real chunk window scores (32tok/stride16, mean-max MaxSim) | 10 | **cosine 1.000000000**, max abs diff 2.09e-7 | ≥ 0.999999 | PASS |
| table shape / dequant constants asserted | — | 63,457 x 256, scale 0.04673713, zero 126 | exact | PASS |
| tokenizer truncation trap (700 words) | — | encodes to >512 ids, 0 UNK retained | no cap | PASS |

## The gate caught a real bug — this is why it ran before integration

The first run failed, and not marginally:

```
rows=100  max_abs_diff=0.636469126   <-- FAIL
scores n=10  cosine=0.982702176      <-- FAIL
```

Cause: `(self.raw[i] - self.zero) as f32` evaluates `u8 - u8` **first**, which
underflows for every byte below the zero point and **wraps in a release build**
(`104 - 126 == 234`). Every negative weight came out positive. Fixed by casting
before subtracting; the comment in `row_into` records the measurement.

This is the exact class of error a plausible-looking implementation ships
silently: the scores were still ordered plausibly, the leg still ran, and
`quick --locator maxsim-rrf` produced output — a reviewer would have seen a
working feature.

## What the reference compares

`ref_rows.tsv` — 100 deterministic table rows (seeded `default_rng(20261119)`),
values at full f32 precision, compared element-wise.

`ref_scores.tsv` — 10 real (query, chunk) pairs where the chunk has more than
one window, scored with the same grid the shipped path uses. **Both sides score
the COLLAPSED single-line body**, because that is the string the TSV carries;
scoring the original on the python side while writing the collapsed form would
have compared two different tokenizations and failed for the wrong reason.

## Runtime cost, measured on this box

Single query over `probe/corpus` (25 candidates, all windowed), release build:

| | locator ms | judge pairs |
|---|---:|---:|
| `--locator off` | 0 | 25 |
| `--locator pick` | 55 | 25 (1.00x) |
| `--locator maxsim-rrf` | 55 | 50 (2.00x on this query) |

The `2.00x` there is the formula `1 + windowed/total` with `windowed == total ==
25` — every candidate in this corpus query is >32 tokens. On the full probe set
the fraction is 379/1021, i.e. **1.36x**, which is the number in `CLI.md`.

RSS: the table is held as-read, **16.2 MB of u8** (`resident_bytes`), printed on
the activation line as `table 15.5 MB` (MiB). Dequantizing to f32 would cost
65 MB; rows are dequantized on use instead.
