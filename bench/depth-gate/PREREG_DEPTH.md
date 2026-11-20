# Pre-registration: the depth gate (CoREB full-120)

Written and committed **before any inference**. The A-replicate run below is the
first thing that executes after this commit.

## The measured motivation (banked, not re-derived)

The shipped NL static depth **25** puts **0 of the 17 known CoREB misses** in the
candidate union. Depth **40** puts **10 in-union** (ranks 20–33); depth **50–60**
puts **13** (ranks 20–46). Quick's judge is verified to rank in-pool answers
every time on the banked record, so the only open questions are **conversion on
the wider, noisier pool** and **cost**.

Out of scope by construction: **idx 32, 77, 81, 94** are true vocabulary misses
(the answer is not reachable at any depth tested) and no gate can recover them.

## Setup

| | |
|---|---|
| tree | `/media/ray/data/scratch/coreb-locator-tree` (900 files) |
| binary | `./target/release/egr` (`egr 0.7.0`), `env -u ORT_DYLIB_PATH` |
| queries | the **same 120-query picked set and order** as `bench/locator-rust/coreb_gate.py` — first 120 `language_constraint == "none"`, rel=2 qrels; **no new sampling** |
| judge | default `hs1`, **full pipeline** (NOT `--fast`): the judge must run, that is what is being measured |
| k | **10** for every arm |
| arms | sequential, never concurrent; sentinel `--ceiling-ram 900` per arm; `free -m` before each |

### The JSON key trap, pre-recorded

The ladder harness that produced the motivation read the key `hits` and silently
scored a false **0/17** — a wrong-key read returns `[]` without an error.
**This harness asserts `"results"` is present and non-empty on every query
before scoring it**, and fails loudly rather than scoring a silent zero.

## Arms

| arm | flags |
|---|---|
| **A-replicate** | shipped defaults (no depth/cap flags) |
| **D40** | `--static-depth 40 --union-cap 40` |
| **D50** | `--static-depth 50 --union-cap 50` |

**A-replicate must reproduce the banked 103 found / 64 top1.** A mismatch
**voids the gate and is reported as baseline drift**, not as a gate result — the
banked number came from the same binary lineage, same tree, same query sample, so
a drift means something else changed and no D-arm number below it is comparable.

Probe coroutine: **A-replicate + D40 only** on the probe corpus, 48 scored
queries, banked pools. Run as a **real-binary** run against `probe/corpus` with
the standard 50 queries, scored per the banked methodology (expected file within
the top 10), and labelled as a real-binary run.

## Criteria

**C1 (primary).** D40 `found@10` **> 103** with **p < 0.05** vs banked `off`
(paired **McNemar** + **Wilson bands** for both arms). **The gains must come from
the named 17's conversions** — every recovered query is listed with its
before/after rank. A gain that arrives from a query outside the 17 is reported as
churn, not as evidence for this lever.

**C2.** D40 `top1` **≥ 60** (banked 64). McNemar reported. Churn on borderline
queries is expected and is **flagged as churn — not sold**.

**C3 (cost, verbatim from the brief).** Median total seconds/query per arm and
judged pairs/query. **If D40's median exceeds 1.5× A-replicate's median, the gate
FAILS on cost regardless of C1.**

**C4 (probe holds).** Probe `found 45`, `top1 36` at D40 — **exact counts, no
Wilson slack**.

## Verdict rule

**Ship-recommendation = D40 only if C1 AND C3 AND C4 pass.**

D50 is **informational**. If D50 strictly beats D40 on C1 at equal C3 cost, say
so — but the ship candidate is D40 unless the data screams.

## Forbidden moves

- No depth values other than **{40, 50}**.
- No k other than **10**.
- No touching union composition logic.
- No qexpand tokens.
- No BM25 quota changes.

## Known gap, declared before the run

The brief asks me to stage `/tmp/opencode/pool_audit_*.json` and
`/tmp/opencode/pool_depth_ladder_fixed.json` into `bench/depth-gate/`. **Those
files do not exist** — not in `/tmp`, not in `/tmp/opencode`, not in
`/media/ray/data/scratch` (searched by name). They were produced by a different
lane and either already lost or never written to this box's `/tmp`. The report
says so plainly rather than synthesising replacement files; the ladder numbers
are cited as **the brief's banked motivation** and are not re-derived here.

## Expected cost

~120 queries × ~4 s/query ≈ **8 min per arm** plus an hs1 load (~1 s) per arm;
three arms plus the probe coroutine ≈ **~30 min** total. The report states the
measured figure.
