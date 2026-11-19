# Pre-registration: equal-N arbitration (E2 / E2s) + the RRF falsification

Written **before** any number in `REPORT_EQUALN.md` was computed.

## The frame being tested

A per-candidate score is comparable across candidates only if every candidate
receives the same number of judge draws. The old oracle was not a valid ceiling
because N varied with chunk length: `corr(score, N) = +0.298`, and its +2
found@10 sat on the two longest chunks. This lane asks whether, **with N made
equal**, multi-window judging still beats `pick32`, and whether hs1 can be
trusted as a locator.

## A structural fact found while locating the inputs, stated NOW

`blend_bank.json` already banks everything these arms need (`head_logit`,
`maxsim_logit`, `maxsim_conf`, `maxsim_pick`, `win_logits`, `windowed`,
`n_windows`), so no new inference should be necessary. While checking that, one
property matters enough to predate the results:

> **For all 579 non-windowed candidates, `maxsim_logit == head_logit` exactly.**
> Their chunk fits in one window, so the locator's "picked window" IS the whole
> chunk and the second text is byte-identical to the first.

So E2 as specified gives **every candidate nominally 2 draws, but distributes
2 *distinct* draws only to the 442 windowed candidates.** On the 579 short
chunks the second draw is a no-op and `max()` reduces to the head score.

That means E2 is **not automatically fair**, and the brief's hypothesis — "at
equal N every candidate CAN get its second draw, so no rival is favoured" — is
**false as designed**. The honest comparison is therefore two numbers per arm:

- `corr(score, N_nominal)` where `N_nominal = 2` for everyone — this will be
  trivially 0 and proves nothing.
- `corr(score, N_effective)` where `N_effective = 2` for windowed candidates and
  `1` for the rest — **this is the number that decides whether E2 inherits the
  blend's bias**, and it is what criterion 6 below is about.

I am recording this before seeing any ranking metric so that a null cannot be
reported as "E2 was fair because N was constant" when only the nominal count
was constant.

Two ways to make N genuinely equal, and I will report both:

- **E2 as specified**: `max(head, located)` for all, second draw redundant on
  short chunks. Cost exactly 2× (some pairs wasted on duplicates).
- **E2-true**: `max(head, located)` where a short chunk's "second" draw is
  instead **a second arbitrary-but-fixed window** — out of scope here (it
  requires new texts and new inference), so it is named as the untested
  alternative rather than silently conflated with E2.

## Arms

| arm | definition |
|---|---|
| A | shipped: head slice only, 1 draw |
| pick32 | MaxSim picks ONE window, 1 draw (reference winner from REPORT_BIAS) |
| **E2** | `max(head, maxsim_located)` for every candidate, 2 nominal draws |
| **E2s** | as E2, but the second draw counts only when `maxsim_conf > 0.20`, else head alone |
| **RRF** | RRF (k=60) over (a) arm-A head rank, (b) potion MaxSim located-window score rank |

## Criteria

**C1 — E2 vs pick32.** E2 must beat pick32's found@10 (47/48) **and** not drop
top1 below pick32's 35/48 to displace it.

**C2 — E2 vs A.** If E2 ≤ A on found@10 (45) **or** drops top1 below 36,
equal-N arbitration fails outright and is reported as failed.

**C3 — judge-as-locator (THE deliverable).** On long chunks (>110 words), for
every within-chunk comparison where E2 gives hs1 two distinct texts, report the
fraction where the answer-bearing text outscored the non-answer text. **Below
50 % ⇒ judge-as-locator is dead and a per-token loader is mandatory.** Report
the raw fraction and its denominator, not a rounded claim.

**C4 — RRF.** Prior from the strategy review: it loses, because 6/27 argmax
agreement means the static leg carries little ranking information. Report actual
metrics; a win contradicts the prior and is the more interesting outcome.

**C5 — latency.** E2 pays exactly 1 extra pair per candidate ⇒ 2× shipped
(50 pairs/query). Confirm the count and report the measured ms. `E2s` should pay
strictly less because gated draws are discarded (report its count too).

**C6 — idx-14 syndrome under E2.** For every UNCHANGED candidate (head score and
text identical to arm A), report whether its rank moved, and attribute each move
to a rival's second draw. Prediction to verify: **at equal *effective* N no
rival is favoured**; at unequal effective N (which is what E2 actually is) the
syndrome should reappear at reduced amplitude. The verdict must say which one
the data shows.

## Reproduction obligation

`pick32` must re-score to **47/48 found, 35/48 top1, 41/48 top3** (REPORT_BIAS)
before any E2 number is trusted, since E2 and pick32 share the locator.

## Method

- No new inference if the bank suffices (it does, by inspection). Every pair
  scored is counted and reported; if a needed (chunk, window) logit is missing,
  name it rather than substituting.
- One hs1 session per process if any inference is needed, reaped afterwards.
- Tokenizer truncation asserted (`n==512 == 0`) on any load.
- Dry-run one query, print the record, inspect before looping.
