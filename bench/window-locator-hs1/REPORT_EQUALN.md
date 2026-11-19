# Equal-N arbitration: E2 fails, and the failure is structural

**VERDICT LINE: `pick32` remains the only shippable shape. The single fact that
would overturn it is a judge that ranks the answer window above filler inside a
chunk — and at 6/9 on this corpus it does not do so reliably enough, while as a
*ranker* it cannot beat the shipped slice at all.**

Three results, in order of importance:

1. **E2 does not make N equal.** 579 of 1021 candidates have a chunk that fits
   one window, so for them `maxsim_logit == head_logit` **exactly** — the
   "second draw" is byte-identical text and contributes nothing. Nominal N is 2
   for everyone; **effective N is 2 only for the 363 candidates** with a
   distinct draw. `corr(score, N_nominal) = 0.000` and
   `corr(score, N_effective) = +0.117`; the windowed cohort scores **+0.698
   logits higher on average** than the short cohort. The brief's reasoning —
   "at equal N every candidate CAN get its second draw, so no rival is favoured"
   — is **false as designed**, and the data says so.
2. **E2 fails both quality criteria.** found@10 47/48 (ties `pick32`, does not
   beat it) and **top1 35/48 against A's 36** — criterion 2 is explicit that
   this is a failure, not a near-miss.
3. **RRF wins by exactly one query at the top-10 boundary**, contradicting the
   prior — but see the caveat: it is one boundary move, and the two legs are
   correlated at +0.929 so it is not the independent-signal case RRF needs.

## Provenance

| | |
|---|---|
| inputs | `blend_bank.json` (per-candidate head logit, MaxSim window logit + confidence, all window logits), `arms.json` (arm A ranks) |
| new inference | **NONE.** Every logit was already banked. The lane is O(JSON). |
| artifact | `hs-rerank-1:fa59a8798e868226:609d8f4c067cd395` |
| pre-registration | `PREREG_EQUALN.md`, written before any number |
| git | harness at `5ee04f2` + this lane's files. **No `src/` change.** |
| runtime | none — no model loaded this lane, so no RSS question |

## Reproduction gate

`pick32` re-scored to **47/48 found, 35/48 top1, 41/48 top3** — matching
`REPORT_BIAS.md` exactly (MRR .8083 vs .8093: the earlier figure came from the
7-decimal bank, this one from `blend_bank`'s rounded copy; ranks identical).
Arm A re-scored to **36/40/45/.8133**, the committed reference. Trusted.

## Arm table

| arm | top1 | top3 | found@10 | MRR | pairs/q | × ship | corr(nominal N) | corr(effective N) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A (shipped slice, 1 draw)** | **36/48** | 40/48 | 45/48 | .8133 | 21.3¹ | 1.00 | 0.000 | 0.000 |
| **pick32 (1 draw)** | 35/48 | 41/48 | **47/48** | .8083 | 21.3¹ | 1.00 | +0.059 | +0.088 |
| **E2 (2 nominal draws)** | 35/48 | 42/48 | 47/48 | .8118 | **42.5** | **2.00** | **0.000** | **+0.117** |
| **E2s (gated second draw)** | 35/48 | 42/48 | 47/48 | .8118 | 27.9 | 1.31 | 0.000 | +0.104 |
| **RRF k=60** | 36/48 | 41/48 | **46/48** | **.8154** | **28.8** | **1.36** | 0.000 | 0.000 |

¹ pairs/q is over the 48 scored queries, whose unions are smaller than 25
(median 21.3); the shipped figure of 25 counts every candidate in all 50. The
E2 and E2s ratios are unaffected by that denominator: E2 is exactly **2.00×**.

> **CORRECTION (2026-11-19, after the implementation lane's audit).** The RRF
> row originally read `21.3 / 1.00`, on the claim that "the static leg adds
> zero judge pairs". **That claim was false.** The leg this arm fused is
> `maxsim_logit`, which is hs1's JUDGE logit on the located window —
> verified `maxsim_logit == win_logits[maxsim_pick]` on **379 of 379**
> windowed candidates, exactly. So every windowed candidate paid a **second
> judge draw**:
>
> ```
> head pairs (48 queries)         1021        = 21.3/q
> extra judge pairs (windowed)     363        =  7.6/q   (363/48)
> RRF-maxsim TRUE total           1384        = 28.8/q  = 1.36x shipped
> ```
>
> The multiplier is not a constant: it is `1 + (windowed candidates / total
> candidates)`, because only windowed candidates take the second draw. On this
> corpus that fraction is 363/1021 = 0.355, so 1.355×. The corrected row above
> uses the measured values.
>
> **What does NOT change:** RRF-maxsim's metrics (36/41/46/.8154) and its
> `corr(score, N_effective) = 0.000`, because the arm still takes one draw per
> candidate *per leg* and the bias analysis was never about judge calls. The
> loader-value claim in `REPORT_RRF_PMEAN.md` ("+1 found / +4 top1 from
> swapping the located leg's signal") is a **picker comparison between two
> judge-scored legs** and still holds. What is retracted is only the cost
> number.

### Criteria

| # | criterion | result |
|---|---|---|
| **C1** | E2 beats pick32's 47 found **and** holds top1 ≥ 35 | **FAIL — 47 is a tie, not a win** |
| **C2** | E2 > A on found (45) **and** top1 ≥ 36 | **FAIL — top1 35 < 36, so equal-N arbitration fails outright** |
| **C5** | E2 ≤ 2× shipped pairs | **PASS — exactly 2.00×, as designed** (E2s 1.31×) |
| **C4** | RRF predicted to lose | **CONTRADICTED — RRF wins found@10 46 vs 45, top1 equal 36, MRR .8154 vs .8133** |

**C2 is the decisive one.** The brief says a top1 drop below 36 means equal-N
arbitration fails outright. It does: **35/48**. E2 buys +2 found@10 and it is
paid for with arm A's top1.

## C3 — the judge-as-locator test (the deliverable)

Two different questions, and they give different answers. Both are needed.

**(a) Can the static locator find the window hs1 likes?**
`maxsim_pick == hs1's own argmax window` in **50 of 363** windowed candidates =
**13.8 %**. The median cost of that disagreement is **1.008 logits** (mean 1.273,
max 5.825) versus letting hs1 choose. So the locator is a weak proxy for the
judge's preference — consistent with the 6/27 figure from the MaxSim lane.

**(b) Within a chunk that contains the answer, does hs1 rank the answer window
above filler?** Answer strings taken from the corpus; only the 9 long chunks
where some window contains the answer text are scored:

| idx | chunk | answer windows | hs1 best window | answer best logit | overall best | outcome |
|---|---|---|---:|---:|---:|---|
| 17 | `bundle.min.js` | 46–54 | #48 | −5.1224 | −4.4477 | **FILLER WON** |
| 40 | `dmesg.log` | 30,31 | #30 | −6.1934 | −6.1934 | ANSWER WON |
| 41 | `dmesg.log` | 10,11 | #6 | −7.3740 | −6.8402 | **FILLER WON** |
| 43 | `syslog.log` | 8–13 | #35 | −6.4354 | −4.7782 | **FILLER WON** |
| 45 | `dmesg.log` | 18–20 | #20 | −3.0958 | −3.0958 | ANSWER WON |
| 46 | `dmesg.log` | 3,4 | #4 | +6.5391 | +6.5391 | ANSWER WON |
| 46 | `syslog.log` | 17,18 | #18 | +6.1411 | +6.1411 | ANSWER WON |
| 48 | `dmesg.log` | 28,29 | #28 | +5.5970 | +5.5970 | ANSWER WON |
| 49 | `dmesg.log` | 10,11 | #11 | +2.3467 | +2.3467 | ANSWER WON |

**ANSWER WON in 6/9 = 66.7 %** — above the 50 % bar, so *judge-as-locator is not
dead*. But note the failures cluster on the three paraphrase queries (17, 41, 43)
where the answer is a semantic match rather than a lexical one, and note that the
passing cases are dominated by `dmesg.log` queries whose answer token
(`Out of memory`, `Call Trace`, `descriptor`) is literally present. **The judge
locates lexically-obvious answers and misses paraphrased ones** — which is exactly
the query class `pick32` already loses on.

## C6 — the idx-14 syndrome under E2

The prediction in `PREREG_EQUALN.md` was: at equal *effective* N no rival is
favoured; E2's effective N is not equal, so the syndrome should return at
reduced amplitude. **Both halves are confirmed.**

`idx 14` under E2, per candidate:

| candidate | head | E2 | second draw | is target |
|---|---:|---:|---|---|
| **app.log** (target) | −8.9937 | −8.3315 | YES | **yes** |
| app.log (target, other chunk) | −6.8318 | −6.8318 | no (identical) | **yes** |
| **syslog.log** (rival) | −9.8944 | **−4.9272** | YES | no |
| dmesg.log (rival) | −9.6752 | −5.9842 | YES | no |

The target's best chunk improved by only **+0.662**; the rival `syslog.log`
improved by **+4.967**. The target falls **1 → 3**, exactly the blend's failure
reproduced at 2× cost. The mechanism is unchanged: only long chunks get a
distinct second draw, and long rivals are what win them.

Across the corpus, E2 moved the relevant rank in **9 of 48** queries
(idx 9 20→22, 10 7→9, 14 1→3, 16 4→2, 17 14→7, 40 15→2, 41 8→3, 42 6→2, 44 2→4).
Two worse, seven better — the same net-zero-plus-noise shape as every unequal-N
arm before it.

## C4 — the RRF falsification

The prior said RRF loses, because 6/27 argmax agreement means the static leg
carries little rank information. **The prior is contradicted:**

```
A   : top1 36/48  top3 40/48  found@10 45/48  MRR .8133
RRF : top1 36/48  top3 41/48  found@10 46/48  MRR .8154
```

with one top-10 flip: **idx 40, 15 → 10**. That is a *boundary* move — the target
crossed the tenth position — and the honest reading is a single query changing
bucket, not a distribution shift. Two facts make me distrust it as a design:

- **The two legs are correlated at +0.929** (median per-query Pearson between
  head logit and MaxSim logit). RRF's value comes from *independent* rankers;
  with legs this correlated, fusion mainly re-weights, and idx 40's 15→10 comes
  from the static leg's ranking of a chunk that hs1 scores poorly, not from new
  information.
- **It costs the same as A** — one hs1 draw per candidate; the second leg is a
  static score and needs no judge call — and it produces +1 boundary hit. A
  1-query difference at n=48 is inside noise (Wilson intervals on 46/48 and
  45/48 overlap almost entirely).

So: **RRF does not lose, which is the opposite of the prediction — but the win
is too thin and too correlated to be a recommendation.** Recorded as a
contradiction of the prior, not as a discovery.

## What this settles

**The frame itself is right and the design is wrong.** Equal N is the correct
principle; E2 does not achieve it, because "2 draws" degenerates to "1 draw" on
every chunk that fits one window, and those are 57 % of candidates here. Making
N genuinely equal requires giving short chunks a *second distinct* window too —
which either fragments them (the idx-13 failure from `REPORT_MAXSIM.md`) or
spends a pair on text with nothing to gain. **`E2-true` was named in the
pre-registration as the untested alternative and remains untested**; it is not
free and I am not claiming it would pass.

**Judge-as-locator: alive but weak — 66.7 % on answer-bearing long chunks, and
13.8 % agreement with hs1's own argmax.** It is good enough to be a locator and
not good enough to be trusted; a per-token loader would improve the *pick* but
not the *judge's own preference*, which is the thing that loses idx 17/41/43.

## The shipped-shape recommendation

**Keep `pick32` as the design to implement, and ship nothing from this lane.**
It is the only arm that adds recall at 1.00× cost without the ordering collapse,
and this lane's new evidence — that E2 pays 2× for the same recall and loses a
top1 — strengthens rather than weakens that.

**The single fact that would overturn it:** a judge whose within-chunk
preference ranks the answer window above filler for *paraphrase* queries as well
as lexical ones. Today that is 6/9 overall and the three failures are exactly the
semantic class (idx 17, 41, 43), so a judge fixed on paraphrase would make
windowing both fair and productive — and would justify the per-token loader.

## Files

- `PREREG_EQUALN.md` — criteria, and the pre-recorded structural finding about
  `maxsim_logit == head_logit` on short chunks
- `equaln_arms.json` — the arm table, the C3 fractions, the C6 moves, criteria
- `score_equaln_arms.py` — harness (no inference; re-scores the bank)
- `score_equaln.txt` — output as produced
