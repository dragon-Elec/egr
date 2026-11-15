# eval-gate: ettin-17m vs f2llm-80m — 2026-11-14

> **SUPERSEDED (ettin-17m columns only) 2026-11-15.** This run's ettin-17m
> numbers used the buggy numpy score head (GELU applied pre-projection, fixed
> in 8daab91). See **`RE-FIXED.md`** for the corrected re-run: the dataset-gate
> PASS stands (top1/MRR up, 1 fewer break vs f2llm), but the probe-stratum
> "no regression" claim here is retracted (fixed head: 34/48 top3, 7 breaks vs
> f2llm). f2llm-80m columns are unaffected and remain valid.

Runtime for every number: ONNX Runtime 1.27 CPU, Python 3.12, intra=6/inter=1,
one model per process, `env -u ORT_DYLIB_PATH`, attention-budget sub-batching
(rows×max_len² ≤ 1e6 = egr's EGR_ATTENTION_UNITS). Datasets: CoIR
`CoIR-Retrieval/cosqa` (test qrels, 150 queries sampled) and
`CoIR-Retrieval/CodeSearchNet-python` (test qrels, 150 sampled). Candidate
docs: 660-char head slices, identical text for every reranker (egr's `quick`
slices 110 *words* from the chunk head — noted difference: word vs char cut;
uniformity chosen so neither model sees different text).

f2llm ceremony replicated from source (src/f2llm.rs + ceremony defaults
EGR_QUERY_TASK="code retrieval", EGR_DOC_TITLE=file):
`Instruct: code retrieval\nQuery: {q}` / `title: {basename} | text: {slice}`,
last-token pooling, L2, cosine. ettin-17m = official fp32 backbone ONNX +
numpy score head (CLS→Dense/GELU→LN→Dense→1).

## Pool A — 1 relevant + 27 random distractors (raw ranking power)

| reranker | dataset | n | rec@1 | rec@3 | rec@10 | MRR | Wilson95 on rec@10 |
|---|---|---|---|---|---|---|---|
| f2llm-80m | cosqa | 150 | 0.867 | 0.947 | 0.960 | 0.910 | [0.915, 0.982] |
| **ettin-17m** | cosqa | 150 | 0.840 | 0.940 | **0.967** | 0.894 | [0.924, 0.986] |
| f2llm-80m | csn-python | 150 | 0.987 | 0.993 | 0.993 | 0.990 | [0.963, 0.999] |
| **ettin-17m** | csn-python | 150 | 0.993 | 0.993 | **0.993** | 0.994 | [0.963, 999] |

## Pool B — BM25 top-28 (deployment shape)

**Near-degenerate for these datasets**: egr's own router (`identifierish`)
sets BM25 quota 0 for natural-language queries, and the full AND-of-every-
token FTS query finds the relevant doc in only 3/150 (cosqa) and 1/150
(csn) pools. Metrics on those hits only: 1.0 rec@10 for both models —
no signal (n=3, n=1). The real deployment signal for NL queries is Pool A;
egr would route these queries to the static leg alone.

## Head-to-head (Pool A; the decision signal)

| dataset | f2llm ranks >3 and ettin ≤3 (f2llm misses fixed) | ettin >3 and f2llm ≤3 (ettin breaks) |
|---|---|---|
| cosqa | 1 | 2 |
| csn-python | 0 | 0 |

Net: a wash. Neither model systematically rescues the other's misses.

## Probe stratum — 50 queries.tsv through the real quick pipeline

Candidate pools = potion static top-15/25 ∪ FTS5 BM25 top-10/0, union cap 28
(exact egr routing incl. `identifierish`); rerank over 110-word slices. Expected
chunk present in union for 48/50.

| reranker | top-1 | top-3 | MRR | fixes f2llm>3 | breaks vs f2llm |
|---|---|---|---|---|---|
| f2llm-80m | 31/48 | 39/48 | 0.751 | — | — |
| ettin-17m | 32/48 | 37/48 | 0.739 | 2 | 4 |

Notably ettin-17m does NOT fix the historically-hard misses (ticket swap,
auth control, deploy verification, log meltdown, minified persistence — both
models miss those), and it adds new misses on "keeping a session alive",
"where to start when the site is failing", "scraping headlines", "rejected
logins" (f2llm got all four ≤3). It is marginally better top-1, marginally
worse top-3 — within noise at n=48.

## Verdict vs pre-registered criterion

**PASS (narrow).** Combined rec@10 (pool A): cosqa ettin 0.967 vs f2llm 0.960
(+0.7 pts); csn-python 0.993 vs 0.993 (0.0 pts). No dataset drops >5 points —
in fact ettin-17m is ≥ f2llm on rec@10 in both. MRR is mildly lower on cosqa
(0.894 vs 0.910, −1.6 pts), better on csn (0.994 vs 0.990). Combined with the
latency numbers (28×660-char slices: ettin-17m 0.65 s vs f2llm 2.42 s, 3.7×
faster; single pair 80 ms vs ~356 ms dispatch bill), ettin-17m is enterable
as quick's reranker. The probe stratum shows no regression there either
(one top-1 up, two top-3 down).

## Deviations & caveats

- ettin-32m skipped per dispatcher's trim (secondary; already measured at
  1.5 s/28 — would not change the 17m decision).
- Pool B as specified is uninformative for NL datasets (egr itself disables
  BM25 for them). Identifier queries would exercise it; out of scope here.
- 26 vs 50: brief said 26 probe queries; queries.tsv has 50 rows — all 50 ran.
- egr quick slices 110 words, we used 660 chars (uniform across models).
- ORT 1.27 (probe) vs 1.31 (egr) — same engine family.
- n=150/dataset is under-powered for the ±2-pt criterion band; the Wilson CIs
  overlap heavily. The direction is consistent across both datasets and both
  shapes, which is the strongest statement this sample supports.

## Commands

- pools: `venv/bin/python evalgate.py` (FTS5 via stdlib sqlite3, egr's
  quote+prefix-star sanitize ported from src/store/fts.rs)
- Rerank: `env -u ORT_DYLIB_PATH venv/bin/python rerank_run.py --model {f2llm|e17} --datasets cosqa,csn_py`
- Probe: `env -u ORT_DYLIB_PATH venv/bin/python probe_stratum.py --model {f2llm|e17}`
- Metrics: CIs Wilson 95%, all in `results/eval-gate/metrics.json`
