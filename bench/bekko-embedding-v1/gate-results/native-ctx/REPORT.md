# bekko-a25m at NATIVE context — does the 2048 truncation explain the CoREB loss?

**Lane**: 2026-11-16. Question: the committed gate
(`bench/bekko-embedding-v1/gate-results/`, commit `ac44e74`) ran **both** models
with `MAX_TOK=2048` — a ceiling chosen for f2llm's benefit. bekko-a25m is an
8192-context ModernBERT-384 whose stated strength is long documents. Bekko lost
CoREB v2603 T2C by 9.2 pts relative rel2 rec@10 and the gate FAILed. This lane
lifts the ceiling on bekko only and asks whether the loss survives.

Answer: **the loss survives. Native context moves bekko's CoREB rel2 rec@10 by
−0.0005 (i.e. not at all), and the gate's FAIL verdict stands.**

---

## 1. Length census first (the cheap question, asked before the expensive one)

`census_len.py` → `census_len.json`. bekko's own tokenizer
(`models/bekko-a25m/tokenizer.json`, vocab 256k), raw text (bekko's ceremony is
the identity, so raw text is exactly what the embedder is handed).

| corpus | n | p50 | p90 | p95 | p99 | max | >2048 | >3000 | >4096 |
|---|---|---|---|---|---|---|---|---|---|
| CoREB v2603 docs | 1744 | 671 | 1553 | 1822 | 2352 | **3188** | 39 (2.24%) | 3 (0.17%) | 0 |
| CoREB queries | 1123 | 135 | 528 | 634 | 936 | 1150 | 0 | 0 | 0 |
| cosqa subset | 4000 | 93 | 167 | 201 | 268 | 322 | 0 | 0 | 0 |
| soqa subset | 4000 | 158 | 238 | 270 | 346 | 509 | 0 | 0 | 0 |
| probe slices (110 words) | 50 | 74 | 711 | 793 | 794 | 794 | 0 | 0 | 0 |

Tokens lost to the 2048 ceiling over the whole CoREB corpus: **12,944 of
1,352,268 = 0.96%**. The corpus max is 3188 tokens — *below* even a 4096 rung,
and far below bekko's 8192.

Two consequences worth stating plainly:

1. **The truncation hypothesis was already weak before any GPU/CPU time was
   spent.** Only 2.24% of docs could change vector at all.
2. **The comparison is not "8192 vs 2048" in any meaningful sense** — it is
   "untruncated vs untruncated for 97.8% of docs, and untruncated vs truncated
   for 39 docs". The 8192 setting is above the corpus max, so no doc is clipped
   in this run; a 4096 rung would have been equivalent (max 3188). Per the
   Orchestrator's instruction the run used 8192 anyway, and the equivalence is
   verified rather than assumed (dry-run: `is_pinned=False` for all three
   longest docs, encoded length == true length, 0 docs above the ceiling).

Only CoREB could move. cosqa/soqa/probe max out at 322/509/794 tokens — the
2048 ceiling never touched them, so re-running them would be a null operation by
construction.

### The diagnostic that bounds everything: rel2 docs in long documents

From `coreb_native.log`:

```
docs >2048 tok: 39/1744; rel2 docs total 672, of which long: 2 (0.30%)
```

**Only 2 of 672 relevant (rel=2) documents are longer than 2048 tokens.** Even a
perfect improvement on those two docs could move recall by at most
`2/672 = 0.30%` per affected query — and only for the handful of queries whose
qrel set contains them. The 9.2-pt gap to f2llm is ~30× larger than the entire
addressable surface of the truncation hypothesis.

---

## 2. Re-run at native context

`bigate_native.py` is `bigate_lib.py` with **one** change: bekko's tokenizer
ceiling 2048 → 8192. F2llm keeps 2048 (its natural max) and is not re-run — the
committed `coreb_f2llm_t2c.json` row is reused verbatim, as instructed. Ceremony,
pooling, attention-units sub-batching, and metric formulas are byte-identical
copies, so a delta can only come from context.

**Sub-batching behaved as the attention-units rule predicts.** `ATTENTION_UNITS=1e6`
means a row already exceeds the budget at 1024 tokens², so every long row is a
sub-batch of 1 at *either* ceiling: the plan was 1015 sub-batches for 1744 docs,
largest 68 rows of short docs, and the 39 long rows ran as singletons
(`rows=1 seqlen=3188`). No new batching regime was introduced, and no single-row
8192-token forward pass ever occurred — the longest row was 3188 tokens. **No
OOM, no >10 min batch, no fallback to 4096 was needed.**

### Resource discipline

- `free -h` checked before every model load; the run peaked at **1221 MB RSS**
  (single session, one model), well inside the box's margin.
- One model session per process; f2llm was never loaded in this lane.
- `timeout 3600` armed on the driver; `timeout 900` on the probe and dry-run.
- Progress logged to stderr every ~100 docs plus every singleton long row, so a
  wedged 8k block would be visible (`coreb_bekko_native.err`).

---

## 3. Results — CoREB v2603 T2C

| model / setting | n | graded nDCG@10 | rel2 rec@10 |
|---|---|---|---|
| bekko @2048 (committed gate) | 1123 | 0.3993 | 0.5691 |
| **bekko @8192 (native)** | 1123 | **0.3996** | **0.5686** |
| f2llm @2048 (committed, reused) | 1123 | 0.4450 | 0.6614 |

**bekko delta (8192 − 2048): nDCG@10 +0.0003, rel2 rec@10 −0.0005.**

### Per-sub_query_type

| sub_query_type | n | nDCG @2048 | nDCG @8192 | Δ | rec@10 @2048 | rec@10 @8192 | Δ |
|---|---|---|---|---|---|---|---|
| abbreviated | 428 | 0.5303 | 0.5311 | +0.0008 | 0.7635 | 0.7635 | +0.0000 |
| algorithm_search | 189 | 0.0020 | 0.0020 | +0.0000 | 0.0026 | 0.0026 | +0.0000 |
| description_search | 78 | 0.0000 | 0.0000 | +0.0000 | 0.0000 | 0.0000 | +0.0000 |
| full_description | 428 | 0.5164 | 0.5164 | +0.0000 | 0.7286 | 0.7272 | −0.0014 |

Every subtype delta is within ±0.0014 — noise-scale. Reproduction-level churn
confirms the run really did re-embed differently: **94 of 1123 queries changed
their top-10** (33 abbreviated, 32 full_description, 27 algorithm_search, 2
description_search). The ranks moved; the score did not. That is the signature of
a ceiling that was never binding.

Note the two subtypes bekko scores ~0 on (`algorithm_search` 0.0026,
`description_search` 0.0000) are unaffected by context too — those are
short-query/keyword-ish shapes, not a length problem. Their near-zero scores and
f2llm's equally near-zero scores (0.0053 / 0.0064) suggest a corpus/qrel
structural issue in those subtypes, not a model ranking difference; flagging it,
not chasing it here.

### Probe stratum at native context

| setting | n | top1 | top3 | rec@10 | MRR | Wilson95 rec@10 |
|---|---|---|---|---|---|---|
| bekko @2048 | 48 | 0.6250 | 0.7917 | 0.9792 | 0.7321 | [0.891, 0.996] |
| bekko @8192 | 48 | 0.6250 | 0.7917 | 0.9792 | 0.7321 | [0.891, 0.996] |

**Identical rank lists — zero differing queries.** Exactly as the census
predicted (probe slices max 794 tokens). This is the clean null that makes the
CoREB result interpretable: the harness does not drift when the ceiling is
lifted, it only stops clipping.

---

## 4. Self-verification (independent arithmetic, not the harness's own code)

`verify_native.py` deliberately does **not** import the harness's scoring
functions. It reads the raw `ranked` id lists and re-derives gains, DCG, IDCG and
capped rel2 recall from the qrels alone.

```
== CoREB bekko @8192 ==
  queries scored       : 1123
  hand graded nDCG@10  : 0.399553   harness 0.3996    match
  hand rel2 recall@10  : 0.568606   harness 0.5686    match
  rel2 hits 1613 / rel2 docs 2814   (pooled 0.573205 — diagnostic only)

== CoREB bekko @2048 (committed) ==
  hand graded nDCG@10  : 0.399279   harness 0.3993    match
  hand rel2 recall@10  : 0.569141   harness 0.5691    match
  rel2 hits 1615 / rel2 docs 2814   (pooled 0.573916)
```

Arithmetic shown: recall is the **mean of per-query capped ratios** (sum of
per-query ratios 638.5448 / 1123 = 0.568606 at 8192; 639.1448 / 1123 = 0.569141
at 2048). The pooled-hits number (1613/2814) is reported alongside but is *not*
the metric — mixing the two is the classic error here, and the two agree to 0.005
only because most queries have one rel2 doc. The 2-doc drop (1615 → 1613) is the
entire observable effect of un-truncating the corpus.

---

## 5. Verdict arithmetic (pre-registered)

Criterion: *if bekko's CoREB rel2 rec@10 at 8192 lands within 5 points of
f2llm's 0.6614, the original FAIL is re-examined; if the gap stays > 5 points,
the loss is real and the verdict stands.*

```
gap at 2048 : 0.6614 - 0.5691 = 0.0923   (14.0% relative)
gap at 8192 : 0.6614 - 0.5686 = 0.0928   (14.0% relative)
narrowing from native context: -0.05 pts (i.e. it widened by 0.05 pts)
|gap| = 0.0928 > 0.05   ->  VERDICT: FAIL STANDS
```

Secondary: the graded nDCG@10 gap at native context is 0.0454 (0.4450 vs
0.3996), also unchanged in character.

**The 2048 ceiling did not handicap bekko on CoREB.** The loss is real, it is
~9.3 pts relative rec@10 / ~4.5 pts absolute nDCG, and it is attributable to the
model rather than the harness — which is now demonstrable rather than argued,
because the harness is config-exact and the ceiling is lifted.

## 6. Latency cost of native context

| run | docs | wall (doc embed) |
|---|---|---|
| bekko @2048 (committed, `run_coreb.log`) | 1744 | 413.2 s |
| **bekko @8192 (native)** | 1744 | **409.4 s** |

Native context was, if anything, marginally *faster* — inside run-to-run noise.
This is not surprising once the census is known: 1705 of 1744 docs tokenize
identically at either ceiling, and the 39 long docs were already singleton
sub-batches whose cost is linear in their true length, not in the ceiling. The
"quadratic attention at 8k is slow" concern does not materialize because **no doc
in this corpus is 8k tokens long**; the longest is 3188. A genuine 8k-token
document would cost ~6.3× the attention of a 3.2k one per the row·len² budget,
and would still run as a size-1 sub-batch.

Practical conclusion for the egr harness: raising bekko's ceiling is free on this
corpus and strictly safer in general (it removes a class of silent clipping for
long inputs at no measured cost). The gate's FAIL was not caused by that ceiling.

---

## Files

| file | what |
|---|---|
| `census_len.py` / `census_len.json` | token-length census, bekko tokenizer (runs first) |
| `bigate_native.py` | bigate_lib with bekko ceiling 8192; f2llm unchanged at 2048 |
| `dryrun_native.py` / `dryrun_native.json` | one-query dry run; proves no doc is pinned to the ceiling |
| `coreb_native.py` | CoREB T2C scoring at native context |
| `coreb_bekko_t2c_native.json` | raw per-query ranked ids + cosines + summary |
| `coreb_bekko_native.log` / `.err` | run log; progress every 100 docs (stderr) |
| `probe_native.py` / `ranks_bekko_probe_native.json` | probe stratum at native context |
| `verify_native.py` | independent hand-recomputation of nDCG and recall |
| `compare.py` / `compare_native.json` | delta tables + verdict arithmetic |
| `REPORT.md` | this file |

Reproduce:
```bash
cd /media/ray/data/maintainance/basic-RE/egr/bench/bekko-embedding-v1/gate-results/native-ctx
PY=/tmp/opencode/bekko-probe/venv/bin/python
env -u ORT_DYLIB_PATH $PY census_len.py
env -u ORT_DYLIB_PATH timeout 900  $PY dryrun_native.py
env -u ORT_DYLIB_PATH timeout 3600 $PY coreb_native.py --model bekko
env -u ORT_DYLIB_PATH timeout 900  $PY probe_native.py
env -u ORT_DYLIB_PATH timeout 300  $PY verify_native.py coreb_bekko_t2c_native.json
env -u ORT_DYLIB_PATH $PY compare.py
```
