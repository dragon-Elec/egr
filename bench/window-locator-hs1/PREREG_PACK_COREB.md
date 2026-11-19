# Pre-registration: budget packing at 256 tokens on CoREB

Written and committed **before** any number in `REPORT_PACK_COREB.md` exists.

## Why this is not post-hoc shopping

`REPORT_PACK.md` (committed `3375a77`) closed the probe experiment with a
structural finding and **named this exact experiment as the next one, in the
report, before any CoREB number existed**:

> "Run **one** pre-registered arm at a **256-token budget on CoREB** (where
> chunks really exceed it), against the banked `off` baseline of 103 found /
> 64 top1. That is the smallest experiment that makes the budget bind."

The probe could not test packing because `CHUNK_MAX_CHARS = 2000` ≈ 510 tokens
(`src/chunker.rs:20`) while the budget was 600: **922 of 1021 candidates packed
the whole chunk** and only 6 ever reached the budget. CoREB has 24.7 % of its
1744 docs over that cap, so a 256-token budget binds there.

## Arms — exactly two, one grid

One constant changes from the probe lane: **budget 600 → 256**. Grid stays
32-token windows / stride 16 (the grid that won top1 on the probe). All the
machinery is `bench/window-locator-hs1/pack.py`, unchanged: unique-token budget
tracked over merged ranges, selection by MaxSim, packing by original position,
reconstruction from the original chunk bytes.

| arm | selection |
|---|---|
| **P1-256** | pack-free: top windows by MaxSim until 256 unique tokens |
| **P2-256** | head-anchored: the first window's span always included, then top-k from the rest under the same budget |

P2 is the explicit design requirement: the judge must never lose head awareness.
Short candidates (fits one window / chunk under budget) keep the shipped 110-word
slice — the same rule as every prior arm, so short chunks are unchanged and any
delta is attributable to packing.

**One** hs1 draw per candidate, both arms in **one** process/session.

## Baseline — banked, not re-run

`bench/locator-rust/coreb_gate.json`, arm `off`: **103/120 found@10, 64/120
top1**, 15 pairs/q, Wilson 95 % found@10 [0.785, 0.910], top1 [0.444, 0.620].

Same protocol, and this is load-bearing: **same 120-query sample** (first 120
`language_constraint == "none"` in file order), same query selection, same
900-doc tree construction, same doc-group metric (a hit at rank k when the chunk
at rank k belongs to a rel=2 document). The candidate set for each query is the
one `egr quick` itself produces, so the arms re-rank the SAME candidates the
banked baseline ranked — only the judged text differs.

## Criteria

**C1 — recall.** An arm's found@10 must **exceed** `off`'s 103 **and** the two
Wilson 95 % intervals must be **non-overlapping**.

**C2 — no significant top-1 loss.** An arm's top1 must not fall below `off`'s 64
**outside** the Wilson band (the exact failure that killed `pick`: 53/120).

**Pass = C1 AND C2 for at least one arm.** A pass makes that arm a
default-flip *candidate*, subject to explicit confirmation; it does not itself
flip the default.

**Both arms fail ⇒ packing closes for good.** Documented, and no further
packing arms are run.

## What would be needed to pass C1, stated now so the bar is visible

At n = 120, `off`'s Wilson upper bound is 0.910. For an arm's lower bound to
clear it, the arm needs roughly **116/120** found@10 (≈ 0.967) — a ~13-query
improvement over 103. That is a demanding bar and it is the one the brief set.
If the measured arm lands at, say, 108/120 with overlapping bands, that is a
**fail**, and the report says so rather than describing it as "numerically
higher".

## Reporting obligations

- Per arm: found@10 and top1 with Wilson 95 % bands beside `off`'s.
- pairs/query; `max_pair_tokens` (must stay < 2048).
- **Packing breakdown**: how many CoREB candidates actually BOUND at 256 tokens
  (this is the number that decides whether packing was tested at all — the probe
  failed on exactly this and it must not be buried), plus span-count and
  kept-token distributions.
- One printed pack example, end to end, inspected before the sweep.
- Actual wall time.

Artifacts land in `bench/window-locator-hs1/` **immediately** when the run
finishes — not in a scratch directory.
