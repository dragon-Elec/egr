# Pre-registration: RRF with a loader-free leg (RRF-pmean / RRF-static)

Written **before** any metric in `REPORT_RRF_PMEAN.md` was computed.

## The open cell

Every arm that beats shipped-A on found@10 is blocked in Rust by the per-token
MaxSim loader (`pick32` 47, `E2s` 47, `RRF-maxsim` 46). The only selector
reachable in today's binary is potion **mean-pool** — the in-graph `embeddings`
output that `src/quick/potion.rs` already exposes. `blend-pmean` failed as a
*score* blend (46 found, MRR .8043, top1 35). RRF is rank fusion, not a score
blend: scale-free, conservative, and it just contradicted the prior in maxsim
form (46 found, top1 36, MRR .8154 at 1.0× pairs).

**The question: does RRF still work when the located leg is the weaker
mean-pool picker?**

## A coverage fact found while locating the inputs, stated NOW

`blend_bank.json` banks `pmean_conf` (the potion mean-pool cosine of the
mean-pool-picked window) for **461 of 1021** candidates — exactly the windowed
ones. For the other **610** the chunk fits one window, so `run_blend_bank.py`
returned `nan` (there was no window choice to make) and the mean-pool score of
"the whole chunk" was never recorded.

`pools.json`'s `static_top` is available for all candidates, but it is **an
ORDER ONLY — indices, no scores** (`[[25, 41, 0, ...]]`), and in one query
(q30) it covers 15 of a 16-candidate union.

So neither leg has full score coverage. Two loader-free legs are therefore
defined, and **both** are reported rather than picking the flattering one:

| leg | definition | coverage | Rust-reachable |
|---|---|---|---|
| **B-pmean** | `pmean_conf` where numeric; else the candidate's position in `static_top` mapped to a rank | 100 % | yes (mean-pool on the picked window; whole chunk where it is the whole chunk) |
| **B-static** | position in `static_top` (the stage-1 filter's own order) | 100 % (worst rank where absent) | yes (zero new concepts — it is already computed and already in the union) |

For `B-pmean`, wiring two different quantities into one ranking is a
compromise and is labelled as such: 461 candidates rank by a real mean-pool
cosine, 610 by the stage-1 order. If `B-pmean` and `B-static` produce nearly
identical results, that is the honest finding — it means the mean-pool window
score adds nothing over the filter that already ran.

## Arms

| arm | definition |
|---|---|
| A | shipped: head slice, 1 draw — the reference |
| RRF-maxsim | head rank ⊕ MaxSim leg rank, k=60 (already measured: 46/48 found) |
| **RRF-pmean** | head rank ⊕ B-pmean rank, k=60 |
| **RRF-static** | head rank ⊕ B-static rank, k=60 |

All four pay the **same** cost as A: one hs1 draw per candidate; both second
legs are static and need no judge call. Pairs/query is reported to confirm
that, not assumed.

## Criteria

**C1 — loader-free improvement.** `RRF-pmean` must reach found@10 ≥ 46 **and**
top1 ≥ 36. **45 found = null: report and stop**, do not shop further variants.

**C2 — leg-leg correlation.** Report Spearman between the two legs' ranks, the
same statistic used for maxsim-RRF (+0.929). **If the pmean legs correlate
higher than that, or the fusion is inert (identical to A), say so plainly** —
an inert fusion is a null even if the metric wiggles by one query.

**C3 — the three lost queries.** One line each on idx 9, 17, 40: which move, if
any, and to where.

**C4 — inertness guard (added here, not after seeing numbers).** If
`RRF-pmean`'s ranking is identical to A for **every** query, the arm is
inert and the result is a null regardless of any metric that happens to
differ. Report the count of queries whose relevant rank changed.

## Method

- **No model load, no inference.** This is O(JSON) over `blend_bank.json` +
  `pools.json` + `arms.json`. Stated so the RAM constraint is visibly respected.
- Same metrics definition as every report in this directory (candidate-set
  misses excluded, denominator reported).
- Reproduction gate: `A` must re-score to 36/40/45/.8133 and `RRF-maxsim` to
  46 found / 36 top1 / .8154 before either new arm is trusted.
