# jina-reranker-v1-tiny-en as an 8k-native judge (2026-11-19)

**VERDICT: the decisive test does NOT clear. Full-chunk context gains jina-tiny
+1 found@10 and +1 top1 — half of the pre-registered +2 — with nothing falling,
and every one of those gains lands on a query whose relevant chunk is 167–262
words. Context helps *a little*, exactly where the cut is, and nowhere else. The
window problem is real but small; a cheap 8k reader is not the lever that fixes
hs1's paraphrase deficit. The jina judge line is closed on quality, and the
selector/loader road (OpenProvence) is the one this result strengthens.**

The two arms are the same model with one variable (width), so this is a clean
measurement of context — it is not confounded by model quality, which is
measured separately and is clearly worse than hs1's.

## Provenance

| | |
|---|---|
| model | `jinaai/jina-reranker-v1-tiny-en`, Apache-2.0, 4 layers × 384, 33.0M params, native 8192 ctx |
| graph | `onnx/model_int8.onnx` **33,424,854 B**; sha256 `5fa8508528828b4ad9bc97c97b6e020984e3b745fbcb53f0a907e68704f8a18a` — **matches the hub's `x-linked-etag` exactly** |
| tokenizer | `tokenizer.json` 2,030,772 B; sha256 `0046da43cc8c424b317f56b092b0512aaaa65c4f925d2f16af9d9eeb4d0ef902` (hub publishes a git sha1 etag, not a content sha256, for this file — size verified instead) |
| identity | `jina-reranker-v1-tiny-en:5fa8508528828b4a:0046da43cc8c424b` (sha256 prefixes, same convention as `src/judge.rs`) |
| harness | `judge_jina.py`, `run_jina_arms.py`, `score_jina.py`, `analyze_jina.py` in this dir — copies of the committed hs1 harness pattern, **committed harnesses untouched** |
| pools | `bench/window-locator-hs1/pools.json`, unchanged (50 queries, 50 chunks, 1071 candidate pairs per arm) |
| reference | `bench/window-locator-hs1/arms.json` Arm A, reused from disk — **hs1 is never loaded in this process** (one model session per process) |
| runtime | Python `onnxruntime` **1.27.0**, CPU, intra=6 / inter=1 — **REPLICA NUMBER** vs the shipped ORT 1.31 through Rust |
| box | i5-12400F, avail 1.7–2.9 GB during the runs, one session, **peak RSS 467 MB** (VmHWM), 0 swaps |
| git | bench-only; **no `src/` change** |

`PREREG_JINA.md` was written before the first scored pair. Nothing below was
re-framed after the numbers arrived.

**Reproduction check:** after staging, the committed copies were re-run from
their committed location (`JINA_MODEL_DIR=/tmp/opencode/jina-probe python3
jina/run_jina_arms.py --pools pools.json`) and reproduced `30/34/39/.6993` and
`31/34/40/.7038` exactly — the committed harness is the harness that produced
the committed JSON.

## Ceremony — read from the artifact, then asserted

jina-tiny is a **RobertaTokenizer**, a different template from hs1's BERT
`<bos> A <eos> B <eos>` (bos=2, eos=1). The artifact's `post_processor` is
`RobertaProcessing` with `cls=["<s>",0]`, `sep=["</s>",2]`, so a pair encodes as
**`<s> A </s> </s> B </s>`** — two separators, not one. Asserted at load, and
printed in every run:

```
encode("alpha beta", "gamma delta").ids == [0, 28489, 30774, 2, 2, 49121, 33920, 2]
decode(...)                                   == "alpha beta gamma delta"
```

No specials are hand-substituted anywhere; the tokenizer inserts them.

**Truncation was the trap and it was armed.** `tokenizer_config.json` carries
`model_max_length: 512`; the artifact's own `truncation` field is `null`.
`no_truncation()` is called explicitly, a 900-word probe pair encodes to **905
tokens** (proving no 512 cap is in force), and the run asserts
`pairs exactly at 512 tokens == 0` — measured **0 of 2142**. `max_pair_tokens`
= **965**, far under the 8192 ceiling.

Graph I/O matches what `src/infer/ort_rt.rs::OrtScorer` targets:
`input_ids`/`attention_mask` int64 in, `logits [B,1]` float out. Ranking is on
the **raw logit** in both arms, no sigmoid.

## Arms

Denominator 48: idx 18 and 19 have no expected document in the candidate union
(a candidate-recall miss no reranker can fix), reported separately rather than
scored as losses. Same convention as `bench/window-locator/metrics.py`.

| arm | top1 | top3 | found@10 | MRR | ms/query (median) |
|---|---:|---:|---:|---:|---:|
| **hs1-A — 110w slice** (reference, reused) | **36/48** | **40/48** | **45/48** | **.8133** | 800 † |
| **J-slice — jina-tiny, 110w** | 30/48 | 34/48 | 39/48 | .6993 | **349** |
| **J-whole — jina-tiny, whole chunk** | 31/48 | 34/48 | 40/48 | .7038 | **483** |

† hs1's row is the committed per-query median `score_ms` from
`bench/quick-slice/REPORT.md` (real `egr` binary, 50 queries), which is the
number the judge-daemon decision already uses. Jina's is this probe's median
over the same 1071 pairs, session load excluded (184 ms, once).

Latency is the one place jina wins decisively: **2.3× faster than hs1 at the
slice**, and its whole-chunk arm (483 ms) is still **1.65× cheaper than hs1 at
the slice**. Three repeats: run totals were 22.66 / 22.46 / 22.82 s (J-slice)
and 27.93 / 27.94 / 28.41 s (J-whole) — dead stable, and all three runs produced
**bit-identical logits** and identical rankings.

## C1 — reproduction gate: jina is in hs1's ballpark, and behind it

`top1 30 vs 36` and `found@10 39 vs 45` — both exactly at the −6 boundary the
pre-registration allowed, so the gate technically **passes**, and the honest
reading is that a 33M model sits **6 top1 and 6 found@10 behind a 113M one**.
That gap is the expected quality cost of 3.4× fewer parameters and is not the
point of this probe. It does mean jina cannot *replace* hs1 on quality; the
decisive test below is a within-model measurement and is unaffected.

## C2 — THE DECISIVE TEST: J-whole vs J-slice

| delta (whole − slice) | value |
|---|---:|
| top1 | **+1** (30 → 31) |
| top3 | **0** (34 → 34) |
| found@10 | **+1** (39 → 40) |
| MRR | **+0.0045** (.6993 → .7038) |

**Pre-registered bar: found@10 ≥ +2 OR top1 ≥ +2, with top3 and MRR not
falling. Result: gain criterion NOT MET (+1/+1); no-fall criterion MET.**

**Verdict: context does not help this judge enough to matter.** The direction is
right — nothing fell, and both gains are real — but +1/+1 where the criterion
demanded +2 is the *small* version of the effect, and the mechanism explains
why it is small:

**Only 92 of 1071 pairs (8.6%) actually changed text between the arms.** 979
pairs (91.4%) tokenize identically because their chunk is already ≤110 words.
Of the 50 queries, 41 have a relevant chunk ≤110 words and 43 have at least one
candidate that long. The width variable had room to act on 8.6% of the work, and
on that 8.6% it produced +1 found@10.

Restricted to the queries where the *relevant* chunk is cut (9 queries):

| subset | hs1-A | J-slice | J-whole |
|---|---:|---:|---:|
| 9 queries, relevant chunk >110w | 6 top1 / **8 found@10** / .7065 | 5 / **9** / .7048 | 6 / **9** / **.7815** |

Here MRR rises from .7048 to .7815 and top1 from 5 to 6 at equal found@10 — the
effect is concentrated exactly where the hypothesis predicts, and it is a
*ranking* improvement more than a recall one. Sign test on the whole set is
4 improved / 6 worsened, **p = 0.75**: no significant net movement. On the
relevant-cut subset it is **3 improved / 0 worsened (p = 0.25)** — suggestive,
far too few queries to call.

The flips split cleanly by mechanism, and that split is the finding:

| idx | stratum | rank slice → whole | relevant chunk cut? | what moved |
|---|---|---:|---|---|
| 41 | semantic | 5 → 3 | **yes** (167, 262w) | cut chunk, answer in tail |
| 43 | semantic | 7 → 5 | **yes** (14, 247w) | cut chunk, answer in tail |
| 48 | lexical | 2 → 1 | **yes** (167, 262w) | cut chunk |
| 14 | semantic | 11 → 8 | no (71, 21w) | a *competitor* got rescored |
| 0, 1, 2, 8, 17, 44 | semantic | fell 1–2 | **no** | extra text diluted a correct top-3 hit |

Every gain sits on a cut relevant chunk; every loss sits on a query whose
relevant chunk was never cut. That is precisely "context helps where text was
missing, and dilutes where it was not" — the same shape hs1 showed in
`bench/quick-slice`, reproduced in a 33M model at 1/3 the cost.

## C4 — per stratum

`lexical` is 24 queries, `semantic` 26 (24 of which are scored).

| stratum | arm | top1 | top3 | found@10 | MRR |
|---|---|---:|---:|---:|---:|
| lexical | hs1-A | 24/24 | 24/24 | 24/24 | 1.0000 |
| lexical | J-slice | 23/24 | 24/24 | 24/24 | .9792 |
| lexical | J-whole | **24/24** | 24/24 | 24/24 | **1.0000** |
| semantic | hs1-A | 12/24 | 16/24 | **21/24** | **.6266** |
| semantic | J-slice | 7/24 | 10/24 | 15/24 | .4195 |
| semantic | J-whole | 7/24 | 10/24 | 16/24 | .4077 |

**jina's whole-chunk arm recovers hs1's perfect lexical score** (24/24 top1,
1.0000 MRR) — at the slice it misses one. On the semantic stratum it is far
behind hs1 and, note, **MRR falls slightly while found@10 rises** (.4195 →
.4077, 15 → 16): whole-chunk buys one extra top-10 hit and shuffles the rest
down. That is not a paraphrase fix. hs1's paraphrase deficit is **12/24 top1 vs
jina's 7/24** — jina does *worse* on exactly the queries we hoped an 8k reader
would help, so the deficit is not a slicing artefact. This is the single most
decision-relevant row in the report: **a small wide-context judge does not
inherit hs1's paraphrase ability, it loses it.**

The gain in aggregate MRR (+0.0045) against the loss in semantic MRR (−0.0118)
means the aggregate improvement is carried by the one lexical flip (idx 48,
2 → 1); the semantic half of the set moved *backwards* on rank quality. Worth
stating plainly, because "MRR did not fall" is checkable and "MRR did not fall
*because a lexical query flipped*" is the honest version.

## Token stats

| arm | n pairs | median | p90 | max | at the 512 trap | vs 8192 ceiling |
|---|---:|---:|---:|---:|---:|---:|
| J-slice | 1071 | 87 | 626 | 965 | 0 | 8.5% of ceiling |
| J-whole | 1071 | 87 | 626 | **965** | **0** | **11.8% of ceiling** |

The two arms share a median because 91.4% of pairs are the same text. The
whole-chunk maximum is 965 tokens — jina's 8192 ceiling was never within a factor
of 8 of being touched, so this probe never tested the 8k claim itself; it tested
110 words vs up to 262 words.

## Is jina-tiny a judge-seat candidate?

**On quality: no.** It is 6 top1 and 6 found@10 behind hs1 on the same pools,
and the deficit is worst exactly where our product hurts — semantic paraphrase,
7/24 vs 12/24 top1, found@10 15/24 vs 21/24, MRR .4195 vs .6266. It also has flatter
margins than a confident judge should: median top1-vs-top2 gap 0.46 logits at
the slice (min 0.0025 on some query), so its ordering at the top is partly
noise. Swapping hs1 for jina-tiny would be a large, measurable quality
regression to buy latency nobody has asked for.

**On cost: yes, genuinely, and that is the useful residue.** 349 ms/query at the
slice and 483 ms whole-chunk, against hs1's 800 ms, with a 467 MB peak and a
184 ms one-time load, reproduced to the millisecond across three runs. If the
judge ever needs to run over a much larger candidate set — or over whole chunks
for every candidate without a locator — 33M/4-layer is the cost envelope that
makes that affordable. But this probe says the *quality* per token of context is
low: doubling the text bought +1/+1, and the extra +1 was a competitor
rescoring, not the answer surfacing.

**Neither, as a drop-in replacement.** The honest summary is that a 33M 8k-native
judge is a *cheap reader with a flat opinion*, and the thing it cannot do is the
thing hs1 cannot do either — resolve paraphrase. That is model capability, not
context width, and it points the next probe at a **selector** (pick the window
before judging) rather than a **wider reader** (judge more text). The oracle arms
in the hs1 report already said the ceiling for windowing is +1–2 found@10; this
run says the same ceiling holds for a model purpose-built to read wide, so
buying width alone is not the road.
