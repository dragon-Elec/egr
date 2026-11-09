# egr — round 6: verification of `bf94b0b` + `63e45eb`

Reviewer: Saffron · 2026-11-09
Subject: `bf94b0b` ("fix(r5): U2 root canonicalization, U1 claim + scan dedupe, U5 dequant_row
cfg(test)") + `63e45eb` ("spec: sync with code through r5")
Method: diff read + black-box re-probe of every r5 finding + regression sweep of r1–r5 repros.

Companion to `REVIEW.md` (r1), `REVIEW-r2.md` (r2), `REVIEW-r3.md` (r3), `REVIEW-r4.md` (r4),
`REVIEW-r5.md` (r5).

---

## Scoreboard

| ID | Claim | Verdict |
|---|---|---|
| U2 | root canonicalized once at startup | **FIXED** — verified |
| U3 | `status` prints absolute root | **FIXED** — verified |
| U1 | false O(in-scope) claim corrected | **FIXED** — claim now accurate |
| U1b | `scan`/`scan_scoped` deduplicated | **FIXED** — one `scan_inner` |
| U5 | `dequant_row` `#[cfg(test)]` | **FIXED** — verified |
| U6 | spec synced with code | **LARGELY FIXED** — 3 items still stale, see V1–V3 |

Tests: 13 pass. Build: **zero warnings** (first time in the series).

Regression sweep of every r1–r5 repro: all still hold. B1 signed decode, S2 separator scoping,
R4 wildcard escaping, R1 hash-on-write, T2 nested `target/`, T4 relative drop — re-probed, all
correct.

---

## Verified

**U2 — the path-form class is dead.** `root.canonicalize()` at the boundary. The `--root .`
anomaly is gone:

```
$ egr --root . index .     # second run
indexed: 1 of 1 files | 1 unchanged | 1 chunks
```

Was `1 of 3 | 2 binary`. Also verified `--root ..` from a subdirectory: `1 of 1`. And `status`
now prints `/tmp/tmp.…` rather than `.`. This was the right fix at the right layer — one
canonicalization kills the class that produced r3's S2, r4's T4, and r5's U2. Good call doing it
structurally instead of per-site.

**U1 — the claim is now honest.** The doc comment and the spec both say traversal is O(n) in rowid
lookups and only the dot product is skipped. That is exactly what the code does. I measured again
to confirm the shape did not change: scoped RSS 9.7 MB vs unscoped 13.2 MB at 16001 chunks, scoped
0.04 s vs 0.07 s. The scoped path is faster and lighter, just not asymptotically.

One note on the dedupe: `scan_inner` still does `Vec::with_capacity(self.count)` unconditionally,
so the scoped path reserves room for every row even though it will keep a handful. At 16001 chunks
that is 256 KB — invisible, which is why RSS barely moved. At 1M chunks it is 16 MB reserved to
hold ~10 entries. Not a correctness issue and not worth a commit on its own, but when you do the
sorted-rowid jump index for milestone 2, size that `Vec` from the scope, not from `count`.

**U5 — correct.** `#[cfg(test)]` on `dequant_row` with a comment naming B1. The build is now
warning-free, which means the next warning will actually be noticed. That is worth more than it
sounds after five rounds of "1 warning" being normal.

**The dedupe is a real improvement.** `scan` and `scan_scoped` sharing `scan_inner` removes the
~40 lines of duplicated scoring I flagged. They would have drifted — the scoped version was
already missing the tie-break sort in one iteration.

---

## Spec sync: what landed and what did not

The sync is substantial and mostly right. §3 is now EGR2 with the rowid map, the two's-complement
encode/decode pair, and the storage-vs-model quant error budget separated — that last one was my
r1 caveat and it is now stated correctly. §4 has the chars-not-bytes fix and the piece-vs-chunk
cap caveat. §6 has the scope-inside-both-legs rule with the starvation reason. §7 has the
conjunction semantics of the skip tuple, the walk exclusions, the canonicalization note, and the
`--path`/`drop` resolution rules. §9 gained gaps 8, 9, 10. This is the document I have been asking
for since r3.

Three items did not get updated, and one of them will mislead the next reviewer.

### V1. §12.3 still names `store::write_vectors`, which no longer writes the index

§12.3: "does the vector file written by `store::write_vectors` match the §3 byte layout exactly?"

`write_vectors` is now called in exactly one place — `cmd_drop --all`, with empty rows and empty
rowids (main.rs:436). The index path uses `rebuild_vectors_streaming` (main.rs:249) and the drop
path uses `rebuild_vectors_from_db`. So the checklist item points at a function that is no longer
on the hot path, and a reviewer following it literally would audit the empty-file case and call it
done.

Fix: "does the vector file written by `rebuild_vectors_streaming` (index) and
`rebuild_vectors_from_db` (drop) match the §3 byte layout exactly?" — and note that
`write_vectors` survives only for the empty case.

### V2. §12.4 asks a question EGR2 made obsolete

§12.4: "Is row order == rowid order actually guaranteed on every path (rebuild after deletion,
drop --all, force)?"

Under EGR2 there **is no row-order invariant** — that was the whole point of the in-file rowid map,
and §3 now correctly says "rows need not be dense… rowids keep gaps". The checklist item is asking
about a constraint the format deliberately removed. A reviewer who takes it seriously will go
looking for a guarantee that should not exist and may "fix" the code to restore it.

Fix: replace with "does every row have a rowid-map entry, and are rowids unique and > 0?" — which
is the real invariant, and which is also §9.9's open gap.

### V3. §6 still says "top 4k" when the code uses `k * 4`

§6.1 and §6.2 both say "→ top 4k". The code uses `(k * 4)`, which is 40 at the default k=10 and 400
at k=100. I flagged this in r1 as ambiguous and it has now survived six rounds. It is a real
discrepancy: a reader implementing from the spec would over-fetch by 100×, and a reader auditing
the code against the spec would flag a bug that is not there.

Fix: either say "top `4k` candidates (4 × the requested k)" or change the code to a fixed 4000. I
would keep the code and fix the spec — `4k` scales with the request, which is the right behaviour.

### V4. §9.7 is now understated rather than wrong

§9.7: "FTS5 query errors on queries containing unescaped syntax … are not wrapped into friendly
output."

Verified: `egr search '((('` and `egr search 'AND'` both exit 1 with
`Error: fts5: syntax error near "AND"` plus a `Caused by: Error code 1: SQL error or missing
database` chain. So the error **is** propagated with a non-zero exit — the r2 M1 fix is intact —
but the message is raw SQLite, not a friendly "your query has unbalanced quotes/parens" hint.

That is a fair description of the gap as written, so this is not a finding against the spec, just a
note that the wording "not wrapped into friendly output" reads as "silently swallowed" to a new
reader. Suggest: "errors propagate with exit 1 but surface raw SQLite text; a friendly rewrite is
not done."

---

## Carried forward (unchanged, still open, deliberately deferred)

- **R7** — embedder constructed inline at four call sites. Agreed to defer to milestone 2, with the
  standing condition: `build_embedder()` must land in the *same commit* as the real model, or
  `search` will silently run the stub against a real-model index and trip the swap gate on every
  query.
- **S9 / §9.9** — EGR2 `open` validates structure but not rowid semantics (ascending, unique, > 0).
  Now correctly listed as a gap. When you do it, assert all three; a malformed map fails silently,
  which is worse than a missing one.
- **N4-followup / §9.8** — whole-chunk size not independently capped. Correctly documented now.
  Milestone 2 with the model's token budget.
- **U4** — history still contains `egr/index.db` with the 304 `/tmp/opencode` paths in `606fe3b`.
  Working tree is clean; history is not. Scrub before any public release.

---

## Priority

1. **V1, V2** — the two §12 checklist items that now point at the wrong thing. §12 is the section a
   reviewer is told to follow; leaving it stale is how the next audit produces false findings. Two
   small edits.
2. **V3** — `top 4k` vs `k * 4`. One line, six rounds overdue.
3. **V4** — wording only.
4. **U4** — before publishing.

---

## The honest summary

This is the first round where every code claim held. U2 was fixed at the right layer — one
canonicalization at the boundary rather than a fourth per-site patch — and that closes a bug class
that had recurred in three consecutive rounds. U1's claim is now accurate, which matters more than
the optimization would have. The dedupe removed real drift risk. Zero build warnings.

The spec sync is the substantial piece of work I have been asking for since r3, and it is good: §3,
§4, §6, §7, §9 all now describe the code. What is left is §12 — the audit checklist itself — which
still points at `write_vectors` and still asks about a row-order invariant that EGR2 deliberately
removed. That is the one section where staleness actively costs a reviewer time, because it is the
section that tells them what to check.

Fix those two checklist items and this document is finally a contract that matches the code. At
that point I would call milestone 1 audited and clean, with the four deferred items above as the
agreed carry-forward into milestone 2.
