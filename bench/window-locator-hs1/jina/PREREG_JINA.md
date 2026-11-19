# PREREG — jina-reranker-v1-tiny-en as an 8k-native judge (2026-11-19)

**Written BEFORE the first scored pair. No number in this file comes from the
run; the numbers in REPORT_JINA.md are scored against exactly these criteria.**

## The question this probe answers

The hs1 sweeps established three facts (bench/window-locator-hs1/REPORT.md,
REPORT_WIDTH.md):

1. hs1 gets only `slice_words(body, 110)` — the FIRST 110 words. An answer at
   word 162 is invisible to it.
2. Widening the slice does not help; the whole chunk *dilutes* hs1
   (36 → 35/32 top1 as width grew).
3. Window-selection arms need a per-token table loader, which is parked.

So the open question is not "does hs1 want more text" — it plainly does not —
but **is that a context limitation of the model, or a selectivity limitation of
the judge?** jina-reranker-v1-tiny-en is 33M params, Apache-2.0, **native 8192
context**, int8 31.9 MB. Same model in both arms isolates context as the single
variable: no cross-model noise, one 8k-native reader, two widths.

## Arms

| tag | what the judge scores | n candidates |
|---|---|---|
| **hs1-A** | hs1 on the first-110-word slice (REFERENCE, reused from committed `arms.json`) | all in union |
| **J-slice** | jina-tiny on the same first-110-word slice | all in union |
| **J-whole** | jina-tiny on the WHOLE chunk | all in union |

Same 50 queries, same committed pools (`bench/window-locator-hs1/pools.json`),
same metric definitions (`bench/window-locator/metrics.py`): top1 / top3 /
found@10 / MRR over the **scored** denominator (48 — idx 18 and 19 have no
expected document in the union), with candidate-set misses named, never counted
as wins.

## Pre-registered criteria

### C1 — reproduction gate against hs1-A (context, not a gate on the verdict)

hs1-A is `36/48 top1, 40/48 top3, 45/48 found@10, .8133 MRR`. jina-tiny is a
33M model against a 113M one, so **quality loss is expected and is not a
failure of the probe.**

- If jina-tiny reaches `top1 >= 30` (within 6 of 36) **and**
  `found@10 >= 39` (within 6 of 45), it reproduces hs1's ballpark.
- Otherwise state plainly that a 33M model does not hold hs1's quality, and the
  probe becomes **about the delta between jina's own two arms**, not about
  replacing hs1. Either way the decisive test below is unaffected, because it
  compares the same model to itself.

### C2 — THE DECISIVE TEST: J-whole vs J-slice

Same model, same queries, same candidates; the ONLY change is slice → whole.

**Context helps** iff `found@10(J-whole) - found@10(J-slice) >= 2`
**or** `top1(J-whole) - top1(J-slice) >= 2`,
**and** no metric falls: `top3` and `MRR` must each be `>=` the J-slice value
(equality allowed; a 1-point top3 loss alongside a 2-point gain would be a
mixed result, reported as such, not as a clean pass).

- **PASS (context helps even a small judge at width)** → the window problem is
  real and a cheap 8k reader exploits it; the "select a window, then judge"
  road is validated and worth building.
- **FAIL/null/negative** → selectivity binds, context does NOT help any judge
  we have; strengthens the selector/loader road (OpenProvence) and **closes the
  jina line** as a judge seat.

A negative or flat result is a publishable finding here, not a failed run. The
report must not be re-framed after seeing it.

### C3 — Latency

Median ms per 50-query run for both arms (wall clock around the scoring of all
candidate pairs for all 50 queries, session load excluded and reported
separately). hs1's on-record numbers: ~800 ms at slice, ~1028 ms at whole
(REPLICA, Python ORT). jina's numbers are the judge-daemon decision input.

Also recorded: median and max **per-pair token count** for each arm, and the
assertion that nothing truncates (below).

### C4 — Per-stratum breakdown

top1 / top3 / found@10 / MRR split by `stratum` (`lexical` 24 queries,
`semantic` 26) for all three arms. The paraphrase queries are where hs1 fails;
the question is whether jina-tiny does differently there.

## Correctness assertions that must pass BEFORE any arm is trusted

1. **Ceremony read from the artifact, not assumed.** jina-tiny is a
   **RobertaTokenizer** (`tokenizer_class: RobertaTokenizer`,
   `bos/cls = <s> = 0`, `eos/sep = </s> = 2`, `pad = <pad> = 1`) — a DIFFERENT
   ceremony from hs1's BERT `<bos> A <eos> B <eos>` with bos=2/eos=1. The
   tokenizer.json `post_processor` is read at load, the encode example is
   printed and asserted, and the pair template is whatever the artifact says
   (never hand-substituted specials).
2. **Truncation disabled explicitly.** `tokenizer_config.json` says
   `model_max_length: 512`; a `truncation: {max_length: ...}` baked into
   tokenizer.json would silently cut every long chunk. The harness must call
   `no_truncation()` and assert `count == 0` for `n == 512` on a 512+-token
   pair, then assert `max_pair_tokens < max_position_embeddings (8192)`.
3. **Raw logits, no sigmoid** for ranking (a sigmoid compresses exactly the
   gaps that order the list). Both arms ranked identically.
4. **One model session per process**, one ORT session, `env -u ORT_DYLIB_PATH`.

## Provenance policy

Replica numbers: Python `onnxruntime` 1.27.0 CPU vs the shipped path's ORT 1.31
through Rust. Direction and rank order transfer; absolute ms do not, and are
labelled REPLICA everywhere. Model stays in `/tmp/opencode/jina-probe/`;
results are staged into this directory per AGENTS.md staging rule.
