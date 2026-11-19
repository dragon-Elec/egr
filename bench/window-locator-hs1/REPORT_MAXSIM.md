# The per-token MaxSim locator: does better arithmetic solve the picker?

**Added later on the same pools, same judge lineage, same 50 queries** as the
`REPORT.md` in this directory (which covers arms A / B110 / B220 / C110). The
reference arms below are **read from `arms.json`, never re-run**.

**VERDICT, plainly: NO — not as pre-registered.** The pre-registered gate fails
on every arm: `D110-maxsim` does not beat `B110-mean` on found@10 (both 45/48),
and it **fails the idx 40 / idx 42 pair** that was the entire point (idx 40
rank 12, idx 42 rank 6 — `idx40` is still outside the top 10).

**But it is not a "static models can't locate" null either**, and the second
half of this report is the part worth reading:

- `D110-maxsim` improves **MRR over A (.8168 vs .8133)** and takes top1 from
  36 → **37**, i.e. it recovers the whole of the oracle's ordering gain.
- The reason it misses idx 40 is **not the picker**: on the 167-word chunk the
  best window by ANY static score is 110 words of boot filler, and hs1 agrees
  with that static read (−8.8 for the filler window vs −9.0 for one containing
  `USB disconnect`). hs1 is the thing that fails to prefer the answer.
- A 32-token window (added **post-hoc**, clearly labelled) then takes
  **found@10 to 47/48 — one BETTER than the 48-window oracle — and puts both
  idx 40 and idx 42 at rank 2.** It pays for that in top1 (34) and MRR (.8066).

## Provenance

| | |
|---|---|
| new code | `locator_maxsim.py` (locator), `run_d_arms.py` (arms), `score_d_arms.py` (scoring) — in this dir |
| reused unchanged | `judge_hs1.py`, `potion_static.py`, `pipeline.py`, `metrics.py`, `make_pools.py` |
| pools | `pools.json` (committed gate pools) — same file the A/B/C arms used |
| reference arms | `arms.json` (`rank_A`, `rank_B110`, `rank_C110`) — loaded, never re-run |
| hs1 artifact | `hs-rerank-1:fa59a8798e868226:609d8f4c067cd395` (same as the A/B/C run) |
| runtime | Python ORT 1.27 + numpy potion. **REPLICA NUMBERS** — rank order transfers, milliseconds do not. |
| git | harness at `3107b80` + this lane's new files. **No `src/` change.** |

**Tokenizer trap, checked and cleared:** `max_chunk_tokens = 978` and
`n_tokens == 512 == 0`. A baked-in 512 cap would have shown up as a chunk
reading exactly 512 (`dmesg.log` is 978 tokens); it does not.
**No hs1 truncation:** `max_pair_tokens = 971` of an 8192 ceiling.

## The locator

Same 16 MB potion table, different arithmetic — no new model, no training:

```
Q = normalize(table[q_ids])   D = normalize(table[d_ids])
S = Q @ D.T                   score(span) = mean_i  max_{j in span} S[i,j]
```

`Q`/`D` are built with unknown tokens **dropped** (model2vec's reference) and
row-normalized. `top5` variant: sum of the best 5 query rows instead of the
mean, for queries whose weakest token matches nothing anywhere.

## Arms

Pre-registered arms were `D110-maxsim`, `D220-maxsim`, `D110-top5` (+ token-span
diagnostics `D128tok`, `D256tok`). `D32tok`/`D48tok` are **post-hoc**, added
after a diagnostic on idx 40, and are labelled as such everywhere.

| arm | top1 | top3 | found@10 | MRR |
|---|---:|---:|---:|---:|
| A — shipped top-110 slice | 36/48 | 40/48 | 45/48 | .8133 |
| B110-mean — potion mean-pool pick | 36/48 | 40/48 | 45/48 | .8084 |
| C110-oracle — hs1 scores every window | 37/48 | 40/48 | 46/48 | .8273 |
| **D110-maxsim** (pre-registered) | **37/48** | 40/48 | 45/48 | **.8168** |
| **D220-maxsim** (pre-registered) | **37/48** | **41/48** | 45/48 | **.8272** |
| D110-top5 (pre-registered) | 37/48 | 40/48 | 45/48 | .8169 |
| D128tok (diagnostic) | 37/48 | 39/48 | 45/48 | .8199 |
| D256tok (diagnostic) | 37/48 | 42/48 | 44/48 | .8261 |
| **D32tok (POST-HOC)** | 34/48 | 42/48 | **47/48** | .8066 |
| **D48tok (POST-HOC)** | 33/48 | **44/48** | **47/48** | .7951 |

## Pre-registered criteria

Written before the sweep; verdicts computed from the data.

**C1** — beat `B110-mean` on found@10, MRR not below A's, and recover **both**
idx 40 and idx 42 into the top 10.
**C2** — within 1 query of the oracle's found@10 (46) ⇒ "the picker is solved".

| arm | found@10 vs B110 | MRR vs A | idx 40 | idx 42 | C1 | C2 |
|---|---|---|---|---|---|---|
| D110-maxsim | 45 vs 45 ✗ | .8168 ✓ | **12** ✗ | 6 ✓ | **FAIL** | PASS |
| D220-maxsim | 45 vs 45 ✗ | .8272 ✓ | **12** ✗ | 2 ✓ | **FAIL** | PASS |
| D110-top5 | 45 vs 45 ✗ | .8169 ✓ | **11** ✗ | 6 ✓ | **FAIL** | PASS |
| D128tok | 45 vs 45 ✗ | .8199 ✓ | **15** ✗ | 4 ✓ | **FAIL** | PASS |
| D256tok | 44 vs 45 ✗ | .8261 ✓ | **14** ✗ | 4 ✓ | **FAIL** | FAIL |

**No pre-registered arm clears C1.** All five hold idx 42 and none holds idx 40.
So the picker DID fix the thing B110 broke (idx 42: 15 → 6 at 110w, 15 → 2 at
220w) and did NOT fix idx 40.

## Why idx 40 does not move — and it is not the locator

This is the finding. For the query "which peripheral kept dropping and coming
back", the 167-word chunk 37 breaks down like this (hs1 logits measured
directly, no locator involved):

| window handed to hs1 | contains `USB disconnect`? | hs1 logit |
|---|---|---:|
| words 0–110 (head) | no | **−10.267** |
| words 110–167 (tail, has the answer) | **yes** | **−9.038** |
| whole 167-word chunk | **yes** | **−9.694** |
| chunk 36, words 220–262 (boot filler) | no | **−8.067** |
| chunk 36, whole 262 words | no | −9.543 |

Two things follow, and both are unwelcome for the "pick the answer window"
theory:

1. **hs1 itself scores the answer-containing window (−9.04) WORSE than a
   no-answer filler window from the neighbouring chunk (−8.07).** Even the
   oracle cannot make this query rank well by choosing a window; it ranks 7.
   This is the same conclusion `bench/quick-slice/` reached from the other
   direction (whole-chunk changed nothing), and it is a **judge** limitation,
   not a picker one.
2. **The static score agrees with hs1 here** — the 110w MaxSim winner on chunk
   37 is the head window (0.2815 vs 0.2780 for the tail), which has no answer.
   So the picker is not "broken" relative to hs1; both prefer the wrong text.

That is why C1 was never winnable by a 110-word window on this query.

## The post-hoc result, and why it is the interesting one

A diagnostic on idx 40 showed a **32-token** window landing exactly on the
`usb 2-3: USB disconnect` line, with hs1 at **−6.19** instead of −9.4. Swept
over all 50 queries:

| | found@10 | beats oracle? | idx 40 | idx 42 |
|---|---:|---|---:|---:|
| C110-oracle (best of 4×110w) | 46/48 | — | 7 | 7 |
| **D32tok (best of ~32-token spans)** | **47/48** | **yes, +1** | **2** | **2** |
| **D48tok** | **47/48** | **yes, +1** | **1** | **3** |

**A static per-token locator at 32-token resolution finds BOTH documents, and
finds one more document overall than the 110-word oracle could.** The reason is
plain once seen: the answer is one line of a syslog, and a 110-word window is
~350 tokens, so the answer is diluted ~20:1. At 32 tokens it is the window.

### What it costs, stated without spin

`D32tok` top1 falls **36 → 34** and MRR falls **.8133 → .8066**. Three queries
lose rank 1 and those are all **chunks that were already short**:

| idx | relevant chunk | windows D32tok made | A rank | D32 rank |
|---|---|---:|---:|---:|
| 13 | **5 words** (111 tokens) | **6 windows of 2 words** | 1 | 2 |
| 14 | 71 words (367 tokens) | 22 windows, picked 7 words | 1 | 4 |
| 6 | 98 words (263 tokens) | 16 windows, picked 22 words | 1 | 3 |

A fixed 32-token span **shreds short chunks** into fragments, and hs1 judges a
2-word fragment badly. This corpus has median chunk 36 words, so that is not a
corner case — it is most of the corpus.

### Cost: the narrow arm is also CHEAPER

| arm | hs1 pair tokens (max) | hs1 judging time / 50 queries |
|---|---:|---:|
| D110-maxsim | 971 | 41.4 s |
| D32tok | **124** | **9.8 s** |

A 32-token window is ~10× fewer tokens to judge, so the narrow arm runs **4×
faster** (`D48tok` 13.3 s). Narrowing is not a cost/quality trade — it is
cheaper *and* better on recall, and worse only on top1 for short chunks.

**The obvious fix is a floor**: only window a chunk whose token count exceeds
the span by some margin, otherwise hand hs1 the whole chunk (exactly what
`D110-maxsim` already does for short chunks). That combination was **not
measured here** — it is post-hoc reasoning on top of a post-hoc arm, and it
needs its own run before anyone believes it.

## What this says, in one paragraph

A static per-token locator is a **strictly better picker than potion's mean
pool** — same artifact, better arithmetic: it holds idx 42 (which mean-pooling
destroyed) and takes top1 to the oracle's level, at zero extra judging cost.
It does **not** clear the pre-registered gate, because the gate's hardest query
(idx 40) is a case where the JUDGE prefers boot filler to the answer, so no
window choice can win it at 110 words. Narrowing the window to 32 tokens fixes
that query and beats the 110-word oracle on recall, but costs three top-1 hits
on short chunks that the width shreds. **So: arithmetic helps, window width
matters more, and the residual is a judge limitation — not a locator one.**

## Residuals

- **n=48 scored**, idx 18/19 are candidate-set misses. A +1 or −2 difference is
  inside noise; the idx 40/42 mechanism is not (it is a 3-logit swing).
- **Post-hoc arms are post-hoc.** `D32tok`/`D48tok` were chosen after seeing
  idx 40 fail, so their found@10 of 47 is an optimistic estimate, not a
  pre-registered result. The honest statement is "worth a pre-registered run",
  not "solved".
- **Same corpora limitation as before**: 3 of 50 chunks exceed 110 words, so
  the "picker can act" subset is small. The 32-token arm acts on nearly every
  chunk, which is exactly why it changes both recall and top1.
- **Replica numbers** (ORT 1.27, numpy potion).

## Files

- `d_arms.json` — pre-registered arms: per-arm ranks, relevant-candidate
  logits, the window each arm picked (offset, word range, locator score)
- `d_arms.err` — per-query progress + the token-count assertion line
- `d_arms_posthoc.json`, `d_posthoc.err` — the 32/48-token arms, labelled
- `score_d.txt`, `score_d_posthoc.txt` — the scoring output as produced
- `corr.txt` — the locator-vs-hs1 agreement analysis: **Pearson +0.786,
  Spearman +0.415, argmax agreement only 6/27** on (query, long-chunk) pairs.
  A static locator and a cross-encoder agree on *which window* less than a
  quarter of the time; they agree on the *direction* (Pearson .79) but not on
  the argmax. That is the quantitative reason a mean-pool picker is fragile.
- `locator_maxsim.py`, `run_d_arms.py`, `score_d_arms.py` — the harness
