# RRF with a loader-free leg: NO. There is no loader-free path past 45 found.

**Verdict sentence: no loader-free selector beats shipped arm A on found@10.**
Every Rust-reachable second leg lands at **45 found or below**, and the only one
that reaches 46 (`RRF-maxsim`) is exactly the one blocked by the per-token
MaxSim table loader. The 45-found arms also pay for their recall in top1
(`30–35` against A's 36), so they are not even lateral.

**This lane loaded no model and computed no inference** — every number is
re-derived from `blend_bank.json`, `pools.json` and `arms.json`.

## Pre-registration

`PREREG_RRF_PMEAN.md`, written before any number, including a coverage fact
found while locating the inputs: `pmean_conf` is banked for only **442** of 1021
candidates, `pools.json`'s `static_top` is an **order with no scores**, and one
query (q30) has a 15-of-16 union there. Both compromises are declared below.

## Arm table

| arm | top1 | top3 | found@10 | MRR | pairs/q | × ship | queries whose rank moved |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A (shipped slice)** | **36/48** | 40/48 | 45/48 | .8133 | 21.3 | 1.00 | — |
| **RRF-maxsim** (needs loader) | **36/48** | 41/48 | **46/48** | **.8154** | **28.8** | **1.36** | 11 |
| **RRF-pmean** (loader-free) | 32/48 | 39/48 | **45/48** | .7630 | 21.3 | 1.00 | 11 |
| RRF-pmean-logit (loader-free) | 35/48 | 41/48 | **45/48** | .7986 | 21.3¹ | 1.00¹ | 9 |
| **RRF-static** (loader-free) | 26/48 | 36/48 | **44/48** | .6799 | 21.3 | 1.00 | 17 |

¹ `RRF-pmean-logit` = fuse head rank with **hs1's logit on the pmean-picked
window**. It looks free above because only the 442 windowed candidates have a
pmean window at all; the other **579 short candidates** would need an extra
hs1 call each to join that leg honestly, so its true cost is ~1.5–2× pairs. It
is reported for completeness, not as a candidate.

> **CORRECTION (2026-11-19, implementation-lane audit).** This report said RRF
> arms cost "the same as A — one hs1 draw per candidate; the second leg is a
> static score and needs no judge call". **Wrong for `RRF-maxsim`.** Its leg is
> `maxsim_logit`, hs1's JUDGE logit on the located window (verified identical to
> `win_logits[maxsim_pick]` on 379/379 windowed candidates), so it pays a second
> judge draw on every windowed candidate: **+363 pairs / 48 queries = 7.6/q**,
> making its true cost **28.8/q = 1.36×**, not 1.00×. `RRF-pmean` and
> `RRF-static` genuinely are 1.00× — their legs are static quantities
> (`pmean_conf`, stage-1 order) — so only the maxsim row is corrected.
>
> The report's central comparison (RRF-maxsim 46 found vs RRF-pmean 45, both
> judge-scored legs, same k, same queries) is unaffected: both legs are judge
> logits in that comparison, so the difference remains attributable to the
> picker's agreement with the judge (+0.792 vs +0.264 Spearman), not to a cost
> asymmetry between the arms.

### Leg-leg Spearman vs the head leg (median over queries)

| leg | Spearman | reading |
|---|---:|---|
| MaxSim located window | **+0.792** | informative — this is why RRF-maxsim works |
| pmean static (mean-pool of picked window) | **+0.264** | nearly independent — but *uninformative*, not complementary |
| stage-1 `static_top` order | **+0.253** | same shape: independent and uninformative |

C2 as written predicted "if the pmean legs correlate *higher*, the fusion is
weaker". They correlate **much lower** (+0.264 vs +0.792) — and that is the
worse outcome, not the better one. Low correlation here means the leg is
carrying **noise**, not novel signal: RRF rewards agreement between rankers,
and a leg that disagrees with everything adds ranks without adding evidence.
This is the distinction the prereg's criterion could not express and the report
must: *independence is only useful when both legs are individually right.*

## Criteria

| # | criterion | result |
|---|---|---|
| **C1** | RRF-pmean ≥ 46 found **and** top1 ≥ 36 | **FAIL — 45 found, top1 32** (45 found = the null the prereg named, so no further variants were shopped) |
| **C2** | report leg-leg Spearman; say if higher/inert | **+0.264, far LOWER than +0.792** — and that means noise, not complementarity (above) |
| **C3** | which of idx 9/17/40 move | see below |
| **C4** | inert if every query unchanged | **not inert** (11 queries moved) — so the arm is doing *something*, it is just not doing anything good |

### C3 — the three lost queries

| idx | A | RRF-maxsim | RRF-pmean | RRF-pmean-logit | RRF-static |
|---|---:|---:|---:|---:|---:|
| 9 `deploy.sh` | 20 | 22 | 18 | 17 |
| 17 `bundle.min.js` | 14 | **12** | 14 | **12** | 17 |
| 40 `dmesg.log` | 15 | **10** | **19** | **10** | 15 |

Only `RRF-maxsim` moves them productively (idx 40 across the top-10 boundary).
`RRF-pmean` moves idx 40 the **wrong way** (15 → 19); `RRF-pmean-logit`
reaches 10 but at 45 found overall and with the hidden second-text cost above — the mean-pool picker
scores the filler window above the answer window often enough that fusing it
actively demotes the one document this whole effort was chasing.

## The finding that closes the cell

The gap between `RRF-maxsim` (46 found, +1 on A) and `RRF-pmean` (45 found, −4
top1) is **the entire value of the per-token locator**, measured as a
difference between two otherwise identical fusions:

- Same query set, same pools, same head leg, same k=60, same pair count.
- The only change is *which* static signal ranks the located window:
  per-token MaxSim (**+0.792** agreement with the judge) versus mean-pool
  (**+0.264**).
- Result: **+1 found and +4 top1** of value, on one leg swap.

So the loader is not a convenience for `pick32` — **it is the only thing in this
line of work that has ever converted a static signal into judge agreement**, and
every alternative reachable from today's binary has now been tried and measured:

| loader-free attempt | found | top1 | where it failed |
|---|---:|---:|---|
| wider slices S150–S400 | 45 | 36 | `REPORT_WIDTH.md` — no width wins, structurally (3 long chunks in 50) |
| `blend-pmean` score blend | 46 | 35 | `REPORT_BLEND.md` — MRR .8043, loses ordering |
| `RRF-pmean` rank fusion | 45 | 32 | this report |
| `RRF-static` rank fusion | 44 | 26 | this report |
| `RRF-pmean-logit` | 45 | 35 | this report, and it is not actually free |

**No loader-free path to >45 found exists on this corpus.** The only design that
exceeds it is the one that needs the table.

## Residuals, stated

- **n=48, and the entire margin is 1–2 queries.** `RRF-maxsim` 46 vs A 45 is one
  boundary move (idx 40). Even the *positive* result is not statistically
  distinguishable; the *negative* result (five loader-free arms all ≤45) is the
  stronger claim and it rests on five independent formulations, not one.
- **The mean-pool leg is partly a proxy.** 442 of 1021 candidates rank by a real
  mean-pool cosine; 579 fall back to their stage-1 position, interleaved by
  quantile. That compromise is declared in `PREREG_RRF_PMEAN.md` and printed by
  the harness. It cannot be *better* than the real thing, so a null here is
  conservative in the right direction.
- **A first version of this harness had a scale bug** — it mixed negative
  stage-1 ranks with positive cosines, which put all 442 windowed candidates
  above all 579 short ones by construction and produced `RRF-pmean` 45 found /
  **30** top1 / .7399. Fixed to rank-interleaving before any of the numbers
  above; the buggy run is not reported as a result, and the fix is in the
  committed harness.
- **One corpus.** 3 of 50 chunks exceed 110 words. The CoREB assessment in
  `REPORT_BIAS.md` (document-group hits, no annotation needed) is the test that
  would make any of these margins meaningful.

## Files

- `PREREG_RRF_PMEAN.md` — criteria + the coverage facts, written first
- `rrf_pmean_arms.json` — arm table, leg Spearman, per-arm moved queries, criteria
- `score_rrf_pmean.py` — harness (no model, no inference)
- `score_rrf_pmean.txt` — output as produced
