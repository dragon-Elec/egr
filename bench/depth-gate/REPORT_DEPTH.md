# The depth gate: the mechanism works, the cost and the probe regression do not

**Verdict: DO NOT SHIP.** C1 passes strongly, but **C3 fails on cost (1.56× against
a 1.5× ceiling)** and **C4 fails on the probe (44 found, not 45)**. Per the
pre-registered rule — ship only if C1 AND C3 AND C4 — D40 does not qualify.

This is the most interesting null in the series, because the **lever is real**:
depth 40 converts **9 of the 17** known misses, every single one from the named
17, with **zero churn** elsewhere. It is the first intervention on this corpus
that has recovered anything. It just costs more than the gate allowed and it
loses one probe query on the way.

Pre-registered at **`cbe08ff`**, before any inference.

## The baseline check that nearly voided the gate

My first A-replicate run gave **102/120**, not the banked 103 — which my own
prereg says voids the gate as baseline drift. It was **my harness, not the
baseline**: I passed `--per-file 100` where the banked run used the default
`--per-file 3`. Re-running with the banked flags reproduced the banked numbers
**exactly**:

| | found@10 | Wilson 95 % | top1 | Wilson 95 % | median |
|---|---:|---|---:|---|---:|
| **banked `off`** (`coreb_gate.json`) | 103/120 | [0.785, 0.910] | 64/120 | [0.444, 0.620] | — |
| **A-replicate (banked flags)** | **103/120** | **[0.785, 0.910]** | **64/120** | **[0.444, 0.620]** | 2.14 s |

Identical to the digit, bands included. **No drift; the gate is valid.** All
D-arm numbers below use the same banked flags.

## Arm table (120 queries, full pipeline with the judge running)

| arm | found@10 | Wilson 95 % | top1 | Wilson 95 % | median s/q | × A | judged pairs/q |
|---|---:|---|---:|---|---:|---:|---:|
| A-replicate | 103/120 | [0.785, 0.910] | 64/120 | [0.444, 0.620] | 2.14 | 1.00 | **15** |
| **D40** | **112/120** | [0.874, 0.966] | 64/120 | [0.444, 0.620] | 3.33 | **1.56** | **40** |
| D50 | **115/120** | [0.906, 0.982] | 65/120 | [0.444, 0.620] | 4.04 | 1.89 | 49 |

Judged pairs measured directly with `--k 100` over a 20-query sample, because the
shipped binary in this build does not emit `timings_ms.judge_pairs` (that field
belongs to the locator lane and is not in `target/release/egr`).

## Criteria

| # | criterion | result |
|---|---|---|
| **C1** | D40 found@10 > 103, p < 0.05, gains from the named 17 | **PASS** — 112 > 103, **McNemar +9/−0, p = 0.0039**, and **all 9 recoveries are named-17, zero from outside** |
| **C2** | D40 top1 ≥ 60 | **PASS** — 64, but only by churn: **+5/−5, McNemar p = 1.0000** |
| **C3** | D40 median ≤ 1.5× A-replicate | **FAIL** — **3.33 s vs 2.14 s = 1.56×**; judged pairs **15 → 40 (2.67×)** |
| **C4** | probe found 45 / top1 36 at D40, exact | **FAIL** — **44 found** / 36 top1 |

**Ship rule = C1 AND C3 AND C4 → no ship.**

### C1 in detail — every recovery, with before/after rank

| idx | before | **after (D40)** | after (D50) |
|---:|---|---|---:|
| 10 | not in union | **9** | 10 |
| 43 | not in union | **2** | 2 |
| 52 | not in union | **1** | 1 |
| 60 | not in union | **2** | 2 |
| 86 | not in union | **5** | 5 |
| 88 | not in union | **1** | 1 |
| 90 | not in union | **6** | 7 |
| 104 | not in union | **3** | 4 |
| 107 | not in union | **3** | 3 |
| 0 | not in union | — | **3** |
| 74 | not in union | — | **2** |
| 95 | not in union | — | **2** |

Nine conversions at D40, twelve at D50. **Not one gain came from a query outside
the 17**, which is the criterion's requirement and the strongest possible form of
it: this is the lever working exactly as predicted, not a corpus-wide reshuffle
that happened to help.

The four vocabulary misses (idx **32, 77, 81, 94**) were never recovered at any
depth — as the brief predicted, they are out of scope and remain so.

### C2 is churn, and I am not selling it

Top-1 is **64 → 64** at D40: five queries gained rank 1 and five lost it,
McNemar **p = 1.0000**. Identical count, opposite directions. Whatever depth 40
does to the top of the list, it does symmetrically — there is no evidence here
that the deeper pool improves the judge's first pick, only that it changes it.
D50's 65 is +6/−5, p also indistinguishable from chance.

### C3 fails, and it fails for the right reason

The wall-clock ratio is **1.56×**, just over the 1.5× line. It is not a
measurement artifact in the direction that would rescue it:

- Of A's 2.14 s, roughly 1 s is the per-process hs1 load (every query here is a
  separate `egr quick` invocation). So the *work* goes ~1.1 s → ~2.3 s, which is
  **worse than 1.56×, not better**. A warm daemon path would not close the gap.
- The driver is unambiguous: **judged pairs 15 → 40**. Depth 40 admits 25 more
  candidates per query and every one of them is a pair hs1 must score. That is
  what the depth lever *is* — you cannot get the conversions without paying for
  the pool.
- The static leg's own cost barely moves (323 ms at D40 vs ~320 ms at A): the
  extra ~700 ms of internal time is the judge, exactly as expected.

So C3 is a real trade, not a threshold technicality: **+9 found@10 for 2.67× the
judge work.** Whether that is worth it is a product decision, and the gate as
pre-registered says no.

### C4 fails by one query, and the cause is visible

Probe at D40 gives **44/48 found** against A's 45. The queries that moved:

| idx | query | A | D40 | target |
|---|---|---:|---:|---|
| **9** | after uploading, how do we know the change took effect | 20 | **out of top-20** | `deploy.sh` |
| **17** | preventing a burst of keystrokes… | 14 | **out of top-20** | `bundle.min.js` |
| 40 | which peripheral kept dropping and coming back | 15 | 19 | `dmesg.log` |
| 41 | the machine punished a heavy compilation… | 8 | 11 | `dmesg.log` |
| 42 | the disk turned unwritable following metadata damage | 6 | 8 | `dmesg.log` |
| 0, 10 | — | 6→7, 7→9 | | |
| 16 | where selected items persist between visits | 4 | **3** (improved) | `bundle.min.js` |

Six of eight moves are worse. **idx 9 and idx 17 falling out of the top 20 is the
mechanism**: `--union-cap 40` on a corpus whose static leg has only ~50 chunks
means the deeper static leg crowds out the BM25 leg's contributions — and those
two queries are won by short, lexically-obvious files (`deploy.sh` is 25 words,
`bundle.min.js` is a minified bundle). On CoREB, depth+cap 40 is a pure widening;
on the probe it is a replacement, and it displaces exactly the lexical wins.

That is a genuine corpus-dependent regression and C4 was written with no
Wilson slack precisely to catch it.

## D50 — informational, and not a free upgrade

D50 recovers **12** (adds idx 0, 74, 95) at **1.89×** cost and 49 pairs/q, with
top-1 65 (+6/−5, still chance). It strictly beats D40 on C1 and fails C2–C4 no
less. **No reason to prefer it**: 3 extra conversions for +9 pairs/q and a
further regression risk on the probe that was not measured (out of scope by
prereg — only A and D40 ran on the probe).

## What I would tell the user

The depth lever is **the first thing in this entire series that has worked**. Nine
recoveries, all from the named list, zero collateral. If the question is "can
`quick` find paraphrased competitive-programming answers it currently misses on
CoREB", the answer is **yes, with `--static-depth 40 --union-cap 40`**.

What makes this a no-ship rather than a ship is:

1. **2.67× the judge work** for it. On a 120-query corpus that is ~25 extra hs1
   pairs per query; the marginal cost per recovered query is ~2.8 pairs/query
   spent per query recovered — reasonable in isolation, but it crosses the
   pre-registered line.
2. **One probe query lost**, and the loss mechanism (union displacement on short
   lexical wins) is systematic, not noise. A depth change that helps CoREB and
   hurts `deploy.sh`-style lookups is a **routing** question, not a depth
   question — which is precisely what `quick`'s shape router already exists to
   answer.

**The obvious next experiment, named rather than run**: apply depth 40 only to
natural-language queries on a corpus whose union is large enough that widening
does not displace (i.e. gate the cap on `n_chunks > 2 × cap`). That is a routing
change, it is out of this gate's scope, and it needs its own prereg.

## Residuals

- **The ladder audit files named in the brief do not exist.** `/tmp/opencode/`
  `pool_audit_*.json` and `pool_depth_ladder_fixed.json` are absent from `/tmp`,
  `/tmp/opencode` and `/media/ray/data/scratch` (searched by name). The ladder
  figures (0/10/13 members at depths 25/40/50) are cited as **the brief's
  motivation** and are **not** re-derived here. Nothing was synthesised to stand
  in for them.
- n = 120 (CoREB) and 48 scored (probe); Wilson bands and McNemar reported.
- Each query is a separate process, so wall-clock includes a per-query model
  load; the internal `total_ms` decomposition is reported alongside so the ratio
  can be read either way. The cost conclusion holds under both readings.
- `--per-file` must match between arms; my first A-replicate didn't, and the
  discrepancy is documented above rather than quietly re-run.
- Wall time: **1231 s** (first pass, 3 arms incl. cold caches), **264 s**
  (A-replicate re-run), **951 s** (D40+D50 banked flags), **219 s** (probe
  coroutine), **190 s** (pair-count sample).

## Files

- `PREREG_DEPTH.md` — criteria, committed at `cbe08ff` before any inference
- `run_depth_gate.py` — harness, with the `results`-key assertion the prereg
  names (the ladder harness's silent `hits` read that produced a false 0/17)
- `arep_banked_flags.json` — A-replicate at banked flags (103/64, the valid baseline)
- `depth_d40_d50_banked.json` — D40 and D50 at banked flags
- `depth_gate_arms.json`, `depth_gate.err` — the **first** pass, which used
  `--per-file 100` and is kept for the record of the discrepancy, not as a result
