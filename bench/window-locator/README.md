# window-locator

Does replacing `quick`'s 110-word rerank slice with a potion-located window
change the final ranking? **No.** Read `results/report.md` for the numbers; this
file explains how to run the probe and where each piece lives.

## The question

`egr quick` shows the f2llm judge only `slice_words(body, 110)` — the chunk's
**first** 110 words (`src/quick/mod.rs:447`). If the answering text sits past
word 110, the judge never sees it. The proposal was: cut each chunk into 4
overlapping 110-word windows (offsets 0/90/180/270), score each with the cheap
potion static model, and send only the best-scoring window to the judge.

## Headline (replica numbers, 48 scored queries)

| arm | top1 | top3 | rec@10 | MRR |
|---|---|---|---|---|
| A — today (110-word slice) | 0.646 | 0.812 | 0.979 | 0.7513 |
| B — windowed locator | 0.667 | 0.792 | 0.979 | 0.7594 |
| C — oracle window ceiling | 0.646 | 0.812 | 0.979 | 0.7492 |

5 ranks moved (3 up, 2 down), sign test p = 1.00. Only 9 of 50 queries have an
expected chunk longer than 110 words; only 4 relevant chunks keep their answer
past word 110, and 3 of those queries are already at rank 1.

## These are REPLICA numbers

Windowing does not exist in the binary, so the pipeline is re-implemented in
Python here; nothing drives `egr`. Arm A is the shipped rerank unit and
reproduces the committed baseline **50/50 exact** — that gate is what makes the
rest comparable. See `results/report.md` §1.

## Run it

```bash
cd bench/window-locator
env -u ORT_DYLIB_PATH python3 potion_static.py   # artifact gate: numpy == ORT
env -u ORT_DYLIB_PATH python3 make_pools.py --pools committed --out results/pools_committed.json
env -u ORT_DYLIB_PATH python3 make_pools.py --pools replica   --out results/pools_replica_porter.json
env -u ORT_DYLIB_PATH python3 run_arms.py --pools results/pools_committed.json --out results/arms_committed.json
env -u ORT_DYLIB_PATH python3 verify_mechanism.py
env -u ORT_DYLIB_PATH python3 report.py
env -u ORT_DYLIB_PATH python3 render_report.py
```

`run_arms.py --limit 1` is the dry run. Requires system python3 with numpy,
tokenizers, onnxruntime (present on this box); no venv.

## Files

| file | role |
|---|---|
| `egr_chunker.py` | faithful replica of `src/chunker.rs` at shipped defaults |
| `pipeline.py` | route (`identifierish`, 15/10 vs 25/0), potion static leg, porter-FTS5 BM25 leg, union cap 28 |
| `potion_static.py` | potion as a numpy table lookup (ORT cannot expose per-token tensors) + ONNX parity gate |
| `judge_f2llm.py` | f2llm-80m-q8 judge: ceremony, last-token pooling, position_ids, attention budget |
| `make_pools.py` | candidate pools: `committed` (gate mode) or `replica` (fidelity check) |
| `run_arms.py` | the three arms |
| `verify_mechanism.py` | per-chunk window/answer geometry — where the answer actually sits |
| `metrics.py` | rank metrics, Wilson CI, paired sign test |
| `report.py` | gate check + `results/metrics.json` |
| `render_report.py` | `results/report.md` from the artifacts |

## Artifacts in `results/`

| file | what |
|---|---|
| `report.md` | the report — read this |
| `metrics.json` | arms, per stratum, head-to-head, and the movable-headroom counts |
| `gate_check.json` | Arm A vs committed `ranks_f2llm_probe.json` |
| `arms_committed.json` | per-query A/B/C ranks + timings |
| `mechanism.json` | per-chunk window scores and answer word offsets |
| `pools_committed.json` | chunk bodies + unions behind the committed baseline |
| `pools_replica_porter.json` | pools rebuilt from `probe/corpus` (fidelity check) |
| `*.err` | stderr of the runs, kept per AGENTS.md (never discard a harness's stderr) |
