# hs-embed-1 on CoREB v2603 T2C — FAIL

**Verdict: FAIL, decisively, and it also loses to the base model it was fine-tuned
from.** CoREB T2C nDCG@10 **0.3228** against f2llm's **0.4456** is 12.3 points down
where the gate allows 2, and the `full_description` subtype is down **19.1** where
the gate allows 5. The compute story does not rescue it: at a fixed 1,800-char chunk
of code it embeds in **143.7 ms** against f2llm's **139.9 ms**, because its tokenizer
spends **985 tokens** where f2llm spends **464**. "Half the parameters" is true and
buys nothing per chunk.

Nothing was built; this is one Python harness, one model at a time.

## The numbers

CoREB release_v2603, text→code, **all 1,123 queries** and all 1,744 code docs, one
vector per document, cosine, graded nDCG@10 (rel 2 → gain 2, rel 1 → gain 0.5) and
rel2 recall@10.

| model | dims | nDCG@10 | rel2 recall@10 |
|---|---:|---:|---:|
| **f2llm-80m-q8** (the seat) | 320 | **0.4456** | **0.6633** |
| hs-embed-1, 384 | 384 | 0.3228 | 0.4289 |
| hs-embed-1, MRL 256 | 256 | 0.3144 | 0.4181 |
| hs-embed-1, MRL 128 | 128 | 0.2875 | 0.3855 |
| hs-embed-1, MRL 64 | 64 | 0.2329 | 0.3059 |
| *bekko-embedding-v1-a25m* (its base, banked) | 384 | *0.3993* | *0.5691* |
| *`egr quick`* (the shipped pipeline, banked) | — | *0.2607* | *0.3193* |

f2llm is my own measurement through this harness (0.4456 vs the banked 0.445,
delta 0.0006) — the instrument is validated below. bekko's row is that lane's
banked run, not re-measured here.

**The fine-tune is 7.7 points below its own base on code.** The base failed our gate
on 2026-11-16 for exactly this reason; hindsight's general-text fine-tune moved it
further down, not up.

## By subtype — the collapse is where bekko collapsed

| subtype | n | f2llm | hs-embed-1 | delta |
|---|---:|---:|---:|---:|
| abbreviated | 428 | 0.5792 | 0.4478 | **−13.1** |
| full_description | 428 | 0.5883 | 0.3975 | **−19.1** |
| algorithm_search | 189 | 0.0037 | 0.0026 | −0.1 |
| description_search | 78 | 0.0005 | 0.0027 | +0.2 |

The two subtypes that carry all the signal are both past the 5-point limit; the two
`*_search` subtypes are noise-level for every model (the CoREB README says as much:
"T2C `search` subtask is near-impossible"), so their movement is not evidence either
way. Recoverable docs are what separate models here, and hs-embed-1 separates them
worse than f2llm or bekko by 13-19 points.

Recall tells the same story from the other side: it finds a rel-2 document for 43% of
queries where f2llm finds one for 66%.

## The 120-query gate

Corpus restricted to the banked 900-doc tree, first 120 queries with
`language_constraint == "none"`, `found@10` / `top-1` against the rel-2 set. Sampling
and scoring are imported from `bench/coreb/quick_parity.py` (`load_coreb`, `score`),
not re-typed.

| | found@10 | top-1 |
|---|---:|---:|
| hs-embed-1, embedder alone | **113/120** | **62/120** |
| `egr quick`, banked | 112/120 | 66/120 |

On this gate the embedder alone matches the whole pipeline on found@10 and trails by
4 on top-1. That is a different tree and a different instrument from the table above,
and it is why the 1,123-query number matters: over 1,744 docs and graded relevance
the same model is 12 points behind.

## Probe corpus (50 queries, embedder vs pipeline)

| | found@10 | top-1 |
|---|---:|---:|
| hs-embed-1, embedder alone (50 scored) | **47/50** | **33/50** |
| f2llm through `egr quick`, banked (49 scored) | 46/49 | 36/49 |

Per stratum: lexical 23/24 found, 21/24 top-1; semantic 24/26 found, 12/26 top-1. The
misses are the log-shaped ones (`k8s.yaml` from a pod-traffic paraphrase, `dmesg.log`
from "the machine punished a heavy compilation by terminating…", and the bare
`Call Trace` line).

**These are not the same instrument.** The banked number is `quick`: BM25 plus a
static potion stage-1 union of 40, then an hs1 cross-encoder rerank. Mine is chunks
from `pyegr.chunker` (same chunker, one chunk = one unit) ranked by raw cosine, with
no lexical leg and no reranker. The banked denominator is 49 because that pool could
not reach one query's file; all 50 are scorable embedder-side. Three misses on both
sides; hs-embed-1's top-1 is 66% against the pipeline's 73%.

## Cost — and why "half the parameters" is not half the time

Same 1,800-char chunk of CoREB code fed to both models, 128 chunks, median of 3
runs, 6 threads, int8 as shipped, attention budget enforced:

| | hs-embed-1 | f2llm-80m-q8 |
|---|---:|---:|
| tokens per 1,800-char chunk | **985** | **464** |
| chars per token on code | 1.83 | 3.88 |
| ms per chunk (incl. tokenisation) | 143.7 | 139.9 |
| chunks/s | 6.96 | 7.15 |
| tokens/s | 6,857 | 3,319 |
| load | 898 ms | 459 ms |
| peak RSS, CoREB pass | 768 MB | 1,576 MB |

hs-embed-1 is **2.07x faster per token** and needs **2.12x more tokens** for the same
bytes of code, so per chunk it is 2.6% slower. The cause is the tokenizer: it is
Gemma-2-shaped — the normalizer rewrites every space to `▁` and the pre-tokenizer is
Metaspace — so a 4-space indent is four tokens are four tokens, and `(`, `)`, `x`
are each one token out of a 256k vocabulary. f2llm's code tokenizer merges those runs.

At equal *token* counts the card's claim holds: 140-200-token texts cost 18.4 ms on
hs-embed-1 against 45.0 ms on f2llm, and ~780-token texts 90 ms against 255 ms. That
comparison flatters any model whose tokenizer cuts the input finer, which is why the
fixed-text table above is the one to quote.

Shape detail (hs-embed-1, from `bench_speed.py`): 171 tokens → 18.4 ms/chunk
(9,326 tok/s); 782 tokens → 90 ms (8,693 tok/s); 2,048 tokens → 528 ms (3,876 tok/s).
Throughput holds to ~800 tokens and collapses on quadratic attention after it, and
CoREB's docs are long (mean 775 tokens under this tokenizer, p95 1,822, max 3,188), so
most of the corpus time is spent in single-row forwards: the budget rule
`rows x max_len^2 <= 1e6` allows 1-3 rows at these lengths.

## MRL

Truncating the 384-dim output and re-normalising degrades gracefully: 256 costs
0.8 points, 128 costs 3.5, 64 costs 9.0. The 64-dim model is still *below* the
shipped pipeline's 0.2607 nDCG at 0.2329, so the storage argument (64 dims is 5x
smaller than f2llm's 320) buys nothing on a model that is 12 points down.

## Wall clock, and where it went

The full run is **1,123 of 1,123 queries** — no partial split, nothing skipped.
253 s end to end: 0.9 s load, **221.4 s embedding 1,744 documents**, 30.3 s
embedding 1,123 queries, under 0.1 s to rank (a 1,123 x 384 by 384 x 1,744 dot
product) and score.

Split of one 1,800-char chunk (identical text, median of 3):

| | tokenise | forward | total |
|---|---:|---:|---:|
| hs-embed-1 | 0.79 ms | 154.1 ms | 154.9 ms |
| f2llm | 0.53 ms | 143.2 ms | 143.7 ms |

Tokenisation is under 1% of the cost. The forward is the wall, and it scales with
**tokens**, which is why the tokenizer's 2.12x is the number that decides throughput.

Session settings used, explicitly: `intra_op_num_threads = 6` (physical cores),
`inter_op_num_threads = 1`, `graph_optimization_level = ORT_ENABLE_ALL`,
`enable_cpu_mem_arena = true`. One session, one queue, no parallel sessions — two
concurrent queries are 0.76x throughput on this box. Pipelining tokenisation
against `session.run` was not done: at 0.8 ms of 155 ms there is nothing to hide
behind, and the budget rule already forces one row per forward at these lengths.

## The sanity gate, and the harness

Rescoring the banked `bench/coreb/results/baseline_v2603_t2c.jsonl` (1,123 per-query
ranked lists from `egr quick`) with this lane's scorer reproduces **nDCG 0.2607
exactly** and recall **0.3193**, which is the figure the brief quotes. `BASELINE.md`
in that directory prints **0.3206**: that file predates the unique-doc recall cap
(`run_baseline.py` caps a repeated doc id at the pool size after one query scored 2.0
on a one-document pool), and 0.3193 is the capped value. Both are recorded; the
scorer is one implementation (`score.py`), copied line-for-line from
`run_baseline.py`/`coreb_bigate.py`, and it is what scored every new number here.

The second gate: the same harness on f2llm gives 0.4456 / 0.6633 against the banked
0.445 / 0.6614 — nDCG within 0.0006. Without that, the 0.3228 would be unattributable.

Deviations, stated rather than buried:
- **2,048-token cap.** Same cap the f2llm comparator was measured with
  (`bigate_lib.MAX_TOK = 2048`). It also bounds one forward: at 8,192 tokens a single
  global layer's scores are 6 x 8192² x 4 B = 1.6 GB, and this box has ~3 GB free.
  39 of 1,744 docs (2.2%) lose their tail. hs-embed-1's tokenizer sees more text in
  2,048 tokens than f2llm's does, so the cap does not favour f2llm.
- **One vector per document**, where `egr quick` chunks docs over 2,000 chars. That
  is the bekko lane's protocol, and the reason the 0.2607 pipeline row is not
  comparable to the embedder rows without saying so.
- **Paged, length-sorted embedding.** 192 docs per page, RSS checked on every page
  print; peak 768 MB for the hs pass, 1,576 MB for f2llm (that wrapper holds every
  token list and keeps ORT's arena on). Never padded to the longest row; each batch
  is capped at `rows x max_len² <= 1e6` before the forward.

## Files

| file | what it does |
|---|---|
| `README.md` | provenance: sizes, sha256, and what the checkpoint says vs the card |
| `prep_coreb.py` | CoREB parquets → one JSON (pyarrow; no pandas on this box) |
| `hsembed_lib.py` | the model: tokenizer, int8 ONNX, mean pooling, budgeted paging |
| `score.py` | the one scorer; `--banked` is the sanity gate |
| `run_coreb.py` | full T2C: embed, rank, score; `--save-vecs` / `--load-vecs` for MRL |
| `gate120.py` | the 120-query gate on the banked 900-doc tree |
| `probe_eval.py` | the 50-query probe corpus, embedder alone |
| `bench_speed.py` | load time, tokens/s, ms/chunk by shape |
| `chunk_cost.py` | per-chunk cost at fixed text, the fair throughput comparison |
| `results/*.json` | every number above, per-query ranked lists included |

Weights live in `models/hs-embed-1/` (gitignored). No daemon was started; no socket
was touched.
