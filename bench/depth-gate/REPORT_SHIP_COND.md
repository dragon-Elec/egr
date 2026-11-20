# Shipped-configuration confirmation: PASS, both bars

**Verdict: SHIP.** A1 (shipped defaults, no flags, real binary) reproduces the
depth gate's gain on CoREB and holds the probe — and it does so with the router
choosing everything, which is the configuration a user actually gets.

Pre-registered at **`91f5292`** before any inference. Routing commits:
**`8286a4a`** (predicate fix) and **`923a2e0`** (depth conditional), docs at
**`07538bc`**.

## The baselines moved, and the old numbers are shape-stale

| | routing before `8286a4a` | after |
|---|---|---|
| CoREB query shape | **identifier-ish 120/120** | **NL 120/120** |
| CoREB default config | depth 15, cap 28, **quota 10** | depth 40, cap 40, **quota 0** |

**Which numbers in `REPORT_DEPTH.md` are shape-stale:** every `off`/A-replicate
figure there (103/120, 64/120, 2.14 s) was produced by the **identifier** route —
depth 15 + BM25 quota 10. So was the D40 arm's **quota 10** (112/120): it reached
depth 40 through explicit flags while the router still classified those queries
identifier-ish. The depth gain itself is unaffected, but **none of those runs
measured the NL configuration**, and `REPORT_DEPTH.md`'s "shipped defaults" row is
mislabelled by hindsight: it was the identifier default.

## Arm table

| arm | found@10 | Wilson 95 % | top1 | median s/q | × A0 |
|---|---:|---|---:|---:|---:|
| **A0** pre-fix, banked (identifier-routed) | 103/120 | [0.785, 0.910] | 64/120 | 2.14 | 1.00 |
| **A1** shipped (NL depth 40 + cap 40 + quota 0) | **112/120** | [0.874, 0.966] | 64/120 | **3.41** | **1.59** |
| **A2** A1 + `--bm25-quota 10` (shadow) | **112/120** | [0.874, 0.966] | 64/120 | 3.27 | 1.53 |

**Probe (A1, no flags): found@10 45/48, top1 36/48, median 1.77 s.**

## Criteria

| # | bar | measured | verdict |
|---|---|---|---|
| **A1 CoREB** | found@10 ≥ 107 | **112/120** | **PASS** — matches the gate's 112 exactly |
| **A1 probe** | found ≥ 44, top1 ≥ 35 | **45 / 36** | **PASS** — equals the banked 45/36 |
| **A2 vs A1** | shadow only | **112 vs 112, +0** | no third commit needed |
| latency | confirm ≈1.56× | **1.59×** | confirmed |

### C1: the +9 reproduces exactly, and the quota explanation is unnecessary

A1 recovers **+9 / −0** against A0 — the same nine queries, the same count:

`[10, 43, 52, 60, 86, 88, 90, 104, 107]` → ranks **9, 2, 1, 2, 5, 1, 6, 3, 3**.

The prereg allowed a gap from the gate's 112 explained by quota (A1 runs quota 0,
the gate ran quota 10). **There is no gap: 112 = 112.** That is the strongest
form of the result — the BM25 leg was contributing nothing at depth 40, and the
shadow arm confirms it independently.

### A2: the quota shadow says zero, so no third change

A2 (`--bm25-quota 10` on top of the shipped route) gives **112/120, +0 vs A1**,
and is marginally *faster* (3.27 s vs 3.41 s — inside noise; no FTS build worth
speaking of at this corpus size). **A2 < A1 + 3, so the stop condition does not
fire and no quota commit is made.** The NL route's quota-0 default is correct at
depth 40: the static pool already contains the answers, and BM25 adds nothing.

### Probe holds at exactly the banked numbers

**45/48 found, 36/48 top1 — identical to the banked baseline**, with **0 of 48
queries changing rank**. That is better than the bar required (≥44) and it is
worth naming why: the probe's ~50 chunks put it below `2 * cap` = 56, so the
deep route never engages `. The predicate fix does reclassify 5 probe queries
(see below), but at depth 25 both classifications land in the same place, so the
output is byte-identical.

## Shape churn, listed per query

The predicate fix reclassifies **5 of 50** probe queries from identifier to NL
(my earlier estimate of 9 → 13 identifier-ish was computed on a different
variant of the rule; the shipped rule flips 5, in the NL direction):

| idx | words | before → after | rank change |
|---:|---:|---|---|
| 31 | 3 | identifier → **NL** | 1 → **1** |
| 35 | 4 | identifier → **NL** | 1 → **1** |
| 46 | 5 | identifier → **NL** | 1 → **1** |
| 47 | 5 | identifier → **NL** | 1 → **1** |
| 49 | 2 | identifier → **NL** | 1 → **1** |

All five are short keyword-ish phrases that now take the NL leg. **None changed
rank**, because at probe scale the NL and identifier legs converge (depth 25 vs
15 over a 50-chunk corpus, both wider than the answer's position, and quota 0 vs
10 changes nothing when the static leg already holds the top). Recorded rather
than dismissed: churn that happens to be harmless is still churn, and a future
corpus at ~55 chunks would be the first place it could matter.

On CoREB the flip is total (120/120), which is the entire mechanism of the gain
and is stated as such rather than as a depth-only effect.

## Cost

**1.59×** median wall-clock (2.14 → 3.41 s), against the user-approved **1.56×**
measured pre-routing at cap 40 — confirmed, not assumed. The ~40 judged pairs at
cap 40 are the same in both configurations; the small delta is process-to-process
variance, not a new cost.

## What shipped

| commit | what |
|---|---|
| `8286a4a` | predicate fix: a query >6 words is NL; `mixed_case` needs an interior capital. CoREB 120/120 identifier → NL |
| `923a2e0` | NL on `n_chunks >= 2*union_cap` routes depth 40 **and cap 40** (the measured configuration) |
| `07538bc` | CLI.md: the rule, the threshold, why the cap moves with the depth |

Tests: **217 passed / 0 failed / 3 ignored**; zero warnings.

## Residuals

- **n=120 / 48**, one release each; Wilson bands above.
- **A0 is the banked pre-fix run**, not re-run — it is the same binary lineage,
  tree and query sample, but it is a different *shape* of run (identifier
  routing), which is the whole point and is labelled as such.
- The **5-query probe churn** is harmless at 50 chunks and could matter near the
  56-chunk threshold; no test covers that boundary against real retrieval, only
  against the router.
- **`REPORT_DEPTH.md` is shape-stale** for its `off`/A-replicate and D40-quota
  rows (identifier-routed). Its depth conclusion is unaffected; its labels are.
  Flagged here rather than edited, so the record of what was measured when stays
  intact.

## Files

- `PREREG_SHIP_COND.md` — criteria and stop conditions, committed at `91f5292`
- `run_ship_cond.py` — harness (asserts `results` present **and non-empty**)
- `ship_cond_a1.json`, `ship_cond_a2.json` — every query, rank, latency
- `ship_cond_a1.err`, `ship_cond_a2.err` — progress logs
