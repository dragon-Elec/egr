# Pre-registration: query expansion at `quick`'s stage 1

Written and committed **before** any arm number exists.

## Measured motivation (given, not re-derived)

Splitting CoREB's 17 misses from the banked `wholefile_coreb.json` records:
**all 17 are stage-1 pool misses** — the answering document is not in the
candidate union at all (`rank: None`, verified against my own records below), and
**zero are judge misses**. The queries are natural-language paraphrases
("minimum portals to remove from a spaceship network" → a min-cut
implementation) with essentially no shared vocabulary with the answer.

So the lever is query-side: bridge `portals`/`compartments` →
`graph`/`min-cut`/`disconnect`/`edge` **before** potion scores anything.

Miss set, verified `rank is None` in `wholefile_coreb.json` for all 17:
`[0, 10, 32, 43, 52, 59, 60, 74, 77, 81, 86, 88, 90, 94, 95, 104, 107]`

## The invariant that makes this a clean experiment

**Only the query text entering STAGE 1 changes.** Everything else is held:

- stage-1 query = expanded query (potion static leg + the same BM25 quota)
- the union is built exactly as today (same routing, same cap)
- **hs1 judges with the ORIGINAL query**, never the expanded one — expansion must
  not leak into the judge's pairs, or a win could come from the judge reading
  extra words rather than from a better pool.

Mechanically: `egr quick --fast` (stage 1 only, no judge) with the expanded query
gives the pool; then hs1 in python scores `(original_query, body)` for those
candidates. That is the same split the wholefile harness used and it keeps the
real binary in charge of stage 1.

## Arms

| arm | expansion source |
|---|---|
| **E-static** | k=20 nearest table tokens per salient query token in potion vector space; dedup; top ~30 appended |
| **E-hs1** | rank a corpus-derived vocabulary by hs1 on `(query, "code context containing {token}")`; top ~30 appended |
| **E-both** | union of the two, capped ~50 |

**E-hs1's vocabulary is extracted from the corpus, not an external wordlist**:
identifier-ish tokens from the corpus chunks (`[A-Za-z_][A-Za-z0-9_]{2,}`),
ranked by potion-table frequency, top ~5 000 kept. The extraction is recorded in
the report; a derivation that silently used an English wordlist would make the
arm unreproducible.

Salient query tokens for E-static: query tokens minus a fixed stoplist, capped at
~8 so a long query cannot explode the expansion.

## Criteria

**C1 (primary, CoREB).** found@10 must reach **≥ 106/120**, i.e. recover **at
least 3 of the 17**, with the Wilson 95 % band reported beside the banked
`off` (103/120, [0.785, 0.910]).

**C2 (no regression).**
- Probe: A's metrics (36 top1 / 40 top3 / 45 found) must not degrade by **more
  than 1 query on any metric**.
- CoREB: top1 must not fall below 64 outside the Wilson band.

**C3 (cost / pool sanity).** Report pairs/query per arm. The union cap may admit
more candidates after expansion — that is a **cost**, reported, not a win. **The
hs1 pair count delta must stay ≤ +10/query on CoREB or the arm fails on cost**
regardless of quality.

## Forbidden moves, decided now

- **No tuning k** after seeing results (k=20 for E-static, ~30 tokens, ~50 for
  E-both are fixed here).
- **No per-query manual expansions** — no hand-picking tokens for a miss query.
- No change to the judge, to slices, to the union cap, or to the BM25 quota.
- E-static / E-hs1 / E-both is the **full** arm set. If all three fail, that is
  the null and it is reported.

**Named fallback if E-hs1's zero-shot is garbage**: report it honestly — print
the top expansion tokens it produced for one miss query — and treat E-static as
the valid result on its own. A zero-shot token ranking that emits nonsense is a
finding about zero-shot token scoring, not a reason to quietly drop the arm.

## Reporting obligations

- Expansion examples for **3 miss queries**, showing what each arm added.
- Arm table: found / top1 / top3 (probe) with Wilson bands and pairs/q delta.
- C1 / C2 / C3 verdicts stated explicitly.
- **An honest call on each recovered query**: does its expansion show the
  intended semantic bridge (e.g. `portals` → `cut`/`edge`/`disconnect`), or is it
  luck (an expansion token that happens to appear in the target file)? Inspect
  the recovered queries rather than counting them.
- Actual wall time; `max_pair_tokens`; sentinel-wrapped, `--ceiling-ram 900`.

## Cost expectation

120 queries × ~15 candidates × 3 arms ≈ 5 400 hs1 pairs on CoREB, plus ~1 800 on
the probe; single session. Expansion generation is ~120 hs1 calls for E-hs1.
**Estimate ~20 min total across both corpora**; the report states the actual.
