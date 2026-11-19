# blend-max: verified, refuted — the arithmetic reproduces, the head term does not

**VERDICT: the design does NOT pass. No Rust change was made.**
The orchestrator's arithmetic is correct, but it was computed with the wrong
`head` term: the table's numbers reproduce **exactly** only when `head` is the
**first 32-token window** (`win_logits[0]`), not the shipped 110-word slice
`slice_words(body, 110)`. That distinction is not cosmetic — it destroys the
safety property the design is built on.

| head term | top1 | top3 | found@10 | MRR | pairs/q | corr | passes C1–C5? |
|---|---:|---:|---:|---:|---:|---:|---|
| `w0` = window-0 (theirs) | **36/48** | **43/48** | **47/48** | **.8302** | 28.8 | +0.188 | numbers match |
| `slice` = what egr ships | 35/48 | 42/48 | 47/48 | .8118 | 28.8 | +0.125 | **FAIL (top1 35 < 36, MRR .8118 < .8133)** |

## Reproduction: their table, my table

| arm | their top1 | mine | their top3 | mine | their found | mine | their MRR | mine | their pairs/q | mine | their corr | mine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A shipped S110 | 36 | **36** | 40 | **40** | 45 | **45** | .8133 | **.8133** | 25 | **25** | — | — |
| pick32 | 35 | **35** | 41 | **41** | 47 | **47** | .8094 | **.8083** | 25 | **28.8**¹ | 0.000 | **+0.119**² |
| blend, all windowed | 36 | **36** | 43 | **43** | 47 | **47** | .8302 | **.8302** | 29.0 | **28.8**¹ | +0.184 | **+0.188**² |
| blend, conf > 0.20 | 36 | **36** | 43 | **43** | 47 | **47** | .8337 | **.8336** | 28.1 | **27.9** | +0.182 | **+0.186**² |
| blend, conf > 0.26 | 36 | **36** | 44 | **44** | 46 | **46** | .8281 | **.8281** | 26.2 | **26.0** | +0.157 | **+0.161**² |

**Every metric reproduces to the digit.** The two small differences are
denominator arithmetic, not disagreement:

1. **pairs/q**: they count over all **1071** candidates (1071 + 379 extra =
   1450 → 1450/50 = 29.0); I count over the **1021** in the 48 scored queries
   (1021 + 363 = 1384 → 1384/48 = 28.8). Both correct; mine is the same
   denominator as every metric in the row. I confirmed their 379 figure exactly
   over 1071.
2. **corr**: same cause (1071 vs 1021 pairs).

So: **the arithmetic is right and the numbers are real.** What follows is not
about the numbers.

## The head-term error, and why it matters

`win_logits[0]` and `slice_words(body, 110)` are the same string only when the
chunk fits in one 32-token window. Measured over the 1021 scored candidates:

- **579** candidates: identical (short chunks, where both terms are the whole
  chunk).
- **442** candidates: **different** — there, "head" is 32 tokens of text where
  egr ships 110 words.

That changes the meaning of the blend. With `head = window-0`, the score is

    max(first 32 tokens, best 32-token window)

which is a max over draws of the *same width* and **does not contain today's
score at all** — so it can rank a chunk below where egr ranks it today:

> **101 of 1021 candidates score BELOW today's shipped slice**, median
> shortfall **−0.585**, worst **−2.888**.

Examples (idx 0): `cache.rs` −5.307 → −5.719, `auth_server.rs` −6.737 →
−7.308, `onboarding.md` −8.227 → −9.294.

**C4 is therefore violated 101 times by the design as specified**, and the
"cannot score a chunk worse than today" guarantee does not exist for it. With
the correct head term the guarantee does hold — **0 violations in 1021** — but
then C1 fails.

## C4 — monotonicity, exhaustive

| head term | candidates checked | violations | verdict |
|---|---:|---:|---|
| `w0` (orchestrator's) | 1021 | **101** | **FAIL — not monotone against what egr ships** |
| `slice` (shipped) | 1021 | **0** | **PASS** |

## Why a monotone blend still loses top-1 — the flaw in the premise

The design's argument is: `max` cannot lower a candidate's score, so it can only
add recall. **That is true per candidate and false per corpus**, and the
difference is the whole answer.

`idx 14` under the *correct* `slice` blend: the relevant `app.log` chunk is
unchanged at −8.3315, and it falls **1 → 3** anyway, because a *rival* long
chunk got the second draw and jumped:

```
idx14 syslog.log: head(slice) = -9.8944   best 32-token window = -4.9272
                  lift = +4.967          conf 0.427, 36 windows
```

Only long chunks get a second draw. So the blend is monotone **per candidate**
and unfair **across candidates** — exactly the length bias from
`REPORT_BIAS.md`, merely halved (+0.125 instead of +0.298) because only 363 of
1021 candidates participate. "Monotone, therefore safe" does not follow: a
monotone *rescaling* of a subset can still reorder the list.

## Criteria (all arms, pre-registered in `PREREG_BLEND.md`)

| arm | top1≥36 | top3≥41 | found≥46 | MRR≥.8133 | C1 | pairs≤1.5× | C2 | \|corr\|<0.20 | C3 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| blend-slice >0.00 | **35** ✗ | 42 | 47 | .8118 ✗ | **fail** | 28.8 ✓ | pass | +0.125 ✓ | pass | **fail** |
| blend-slice >0.15 | **35** ✗ | 42 | 47 | .8118 ✗ | fail | 28.7 ✓ | pass | +0.121 ✓ | pass | fail |
| blend-slice >0.20 | **35** ✗ | 42 | 47 | .8118 ✗ | fail | 27.9 ✓ | pass | +0.109 ✓ | pass | fail |
| blend-slice >0.26 | **35** ✗ | 41 | **45** | .7996 ✗ | fail | 26.0 ✓ | pass | +0.053 ✓ | pass | fail |
| blend-slice >0.35 | **35** ✗ | 40 | **45** | .7987 ✗ | fail | 23.9 ✓ | pass | +0.020 ✓ | pass | fail |
| blend-w0 >0.00 | 36 | 43 | 47 | .8302 | *would* pass, **C4 violated 101×** | | | | | **fail** |
| blend-w0 >0.20 | 36 | 43 | 47 | .8336 | *would* pass, **C4 violated** | | | | | **fail** |
| blend-w0 >0.35 | **34** ✗ | 41 | 46 | .7948 ✗ | fail | 23.9 ✓ | pass | +0.148 ✓ | pass | fail |
| **blend-pmean** (Rust-reachable) >0.00 | **35** ✗ | 42 | 46 | .8043 ✗ | fail | 30.5 ✓ | pass | +0.168 ✓ | pass | fail |
| blend-pmean >0.15 | **35** ✗ | 42 | 46 | .8033 ✗ | fail | 26.4 ✓ | pass | +0.085 ✓ | pass | fail |
| blend-pmean >0.20 | **35** ✗ | 41 | **45** | .8019 ✗ | fail | 24.0 ✓ | pass | +0.033 ✓ | pass | fail |
| blend-pmean >0.26 | 36 | 40 ✗ | **45** | .8059 ✗ | fail | 22.5 ✓ | pass | −0.007 ✓ | pass | fail |
| blend-pmean >0.35 | 36 | 40 ✗ | **45** | .8133 | fail | 21.8 ✓ | pass | −0.027 ✓ | pass | fail |

**No arm passes all five criteria, and the recommendation gates on C4.** The
`w0` rows above read `C1=Y C2=Y C3=Y` on the metric legs — which is exactly why
C4 has to be part of the gate rather than a footnote: they are not monotone
against what egr ships (101 violations), so they cannot be recommended however
good the metrics look. The scorer emits `NO ARM PASSES ALL CRITERIA` and prints
the violation counts (`slice=0, w0=101`) alongside it.

The curve also shows the trade is
monotone in the wrong direction: raising the threshold reduces the bias and
gives back the recall on the same axis, so there is no point on it that is good
on both.

## C5 — the threshold curve

| threshold | slice: found / top3 / MRR / corr | w0: found / top3 / MRR / corr |
|---|---|---|
| 0.00 | 47 / 42 / .8118 / +0.125 | 47 / 43 / .8302 / +0.188 |
| 0.15 | 47 / 42 / .8118 / +0.121 | 47 / 43 / .8302 / +0.186 |
| 0.20 | 47 / 42 / .8118 / +0.109 | 47 / 43 / .8336 / +0.186 |
| 0.26 | **45** / 41 / .7996 / +0.053 | **46** / 44 / .8281 / +0.161 |
| 0.35 | **45** / 40 / .7987 / +0.020 | **46** / 41 / .7948 / +0.148 |

The recall gain lives **entirely below 0.26**. Above it, the blend degenerates
to today's behaviour and the +2 found@10 disappears. There is no threshold that
keeps the recall *and* the independence.

## Rust reachability — the second blocker, confirmed by reading the source

`src/quick/potion.rs` exposes `PotionEmbedder::{open, embed_batch,
embed_query}` over an ORT graph whose single output is the **in-graph
mean-pooled `embeddings`** vector. There is **no per-token access**, and `ort`
cannot expose an undeclared tensor. So the MaxSim locator that produced every
number above **cannot run in the shipped binary** without a new
embedding-table loader (the numpy path dequantizes the table out of the ONNX
protobuf).

The only Rust-reachable picker is potion-mean-over-windows — the `B110` picker
that destroyed idx 42 in isolation. Under a monotone blend its failure is
capped, so I measured it: **`blend-pmean` is strictly worse than
`blend-maxsim` at every threshold** (46 found at 0.00 vs 47, MRR .8043 vs
.8118). Even if the design had cleared, the Rust-reachable picker loses most of
the gain.

## What I would do instead, from this lane's evidence

`pick32` from `REPORT_BIAS.md` remains the only arm that passes criterion 1,
and it does so **without** the fairness problem, because it takes exactly one
draw from every candidate. The blend's core intuition — "don't throw away a
good window just because the slice is bad" — is right; the implementation that
preserves fairness is **choose one window per candidate**, not *add a window for
some candidates*. A blend that were fair would have to give every candidate the
same number of draws, which means windowing short chunks too, which means
either fragmenting them (the idx-13 failure) or spending pairs with nothing to
gain.

## Status

- **Verification: complete.** Criteria pre-registered in `PREREG_BLEND.md`
  before any number; every metric reproduced or explained; C4 counted
  exhaustively for both head definitions.
- **Rust implementation: not attempted**, for two independent reasons. (1) The
  design fails C1 with the head term egr actually ships, and its apparent pass
  with the `w0` head violates C4 against what egr ships. (2) The winning picker
  needs per-token table access that `src/quick/potion.rs` does not have, and the
  reachable fallback (`pmean`) is measurably worse.
- **No `src/` change, no build.** Per the RAM constraint the verification was
  done entirely by re-scoring existing logits; the only new inference in this
  lane was the 2042-pair bank pass that supplied the two missing columns
  (`head` and `pmean`), which the previous banks never stored. That is stated in
  `PREREG_BLEND.md` too, so the "no new inference" expectation is not silently
  broken — the pass was necessary because per-candidate head logits existed
  nowhere on disk.

## Files

- `PREREG_BLEND.md` — the criteria, written before the numbers
- `blend_bank.json` — per-candidate `head_logit`, window logits, MaxSim pick +
  conf, potion-mean pick + conf (2042-pair inference pass)
- `blend_arms.json` — every arm's metrics, pairs, correlation
- `run_blend_bank.py`, `score_blend_arms.py` — harness
- `score_blend.txt` — the scoring output as produced
