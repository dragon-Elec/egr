# Pre-registration: the shipped configuration's confirmation gate

Written and committed **before any inference**. The routing commits exist
(`8286a4a` predicate fix, `923a2e0` depth conditional); nothing has been measured
against them yet.

## The baselines MOVED, and the old numbers are shape-stale

This is the thing that must be stated plainly, because it invalidates a naive
comparison:

| | routing before `8286a4a` | routing after |
|---|---|---|
| CoREB query shape | **identifier-ish 120/120** | **NL 120/120** |
| CoREB default flags | depth 15, BM25 quota 10 | depth 40, cap 40, **quota 0** |
| probe query shapes | 9/50 identifier-ish | 13/50 identifier-ish |

So **the banked 103/64 "off" baseline was an identifier-routed number**
(depth 15 + BM25 10), and the gate's 112 D40 arm ran quota **10** because it went
through the identifier branch. The **shipped post-fix CoREB configuration is
depth 40 + cap 40 + quota 0** — a combination that has never been measured.

**A0 is therefore declared as the comparison anchor, not re-run**:
`bench/depth-gate/arep_banked_flags.json` (103/120 found, 64/120 top1) is the
pre-fix unflagged baseline, and those records are reused verbatim.

## Arms

| arm | configuration |
|---|---|
| **A0** (anchor, banked) | pre-fix unflagged: 103/120 found, 64/120 top1. Not re-run. |
| **A1** (shipped) | commits `8286a4a` + `923a2e0`, **no flags**: router chooses depth 40 + cap 40 + quota 0 for NL on large corpora, and depth 25 + cap 28 + quota 0 for NL at probe scale. Both corpora. |
| **A2** (quota shadow) | A1 plus explicit `--bm25-quota 10`, CoREB only. Quantifies what the BM25 leg contributes at depth 40 under NL routing. |

All arms: real binary, default judge (`hs1`), **no `--fast`**, k=10, same 120-query
CoREB sample and same 48 scored probe queries as every prior gate.

## Bars

**A1 CoREB:** found@10 **≥ 107** — just outside the banked 103's Wilson upper
bound of 0.910, i.e. beyond the pre-fix band. Report honestly against 112 (the
explicit-flag D40 number) and explain any gap by the quota difference (A1 runs
quota 0; the gate's 112 ran quota 10).

**A1 probe:** found@10 **≥ 44** and top1 **≥ 35**. The bar is 44 rather than 45
because the predicate fix moves query shapes on the probe (9 → 13
identifier-ish), so a per-query delta is expected and must be **individually
listed**, not attributed to depth.

**Latency:** median seconds/query per arm. The user-approved 1.56× was measured
at cap 40; A1 runs the same cap and the same ~40 judged pairs, so cost should be
equivalent — **confirm it, do not assume it.**

## Stop conditions (verbatim)

- **A1 CoREB found < 107**: the predicate fix changed the baseline adversely —
  **STOP**, report, and revert **only** the depth-conditional commit `923a2e0`.
  The predicate fix stands on its own merits and is reported separately.
- **A2 ≥ A1 + 3 queries**: the widened NL route should carry a small BM25 quota.
  That is a **third commit plus a rerun** — **STOP and report** rather than
  shipping a third unmeasured change.
- **Any probe loss beyond the shape-moved queries**: investigate per-query and
  name the mechanism before any verdict.

## Shape churn must be named, not hidden

The predicate fix reclassifies queries. On the probe that is 9 → 13
identifier-ish; on CoREB 120/120 identifier → NL. Every query whose
classification changed is listed with its before/after rank, because that is the
mechanism behind any delta and disguising it as noise would make the whole gate
unreadable.

## Artifacts

`bench/depth-gate/PREREG_SHIP_COND.md` (this file), `ship_cond_a1.json`,
`ship_cond_a2.json`, and `REPORT_SHIP_COND.md`, which must also label which
numbers in `REPORT_DEPTH.md` are identifier-routed and therefore shape-stale.
