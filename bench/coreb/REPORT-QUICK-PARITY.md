# `quick` port vs binary on CoREB T2C (v2603, 120 queries, 900 docs)

**Verdict: the port reproduces the binary on CoREB.** Same found@10, same top-1,
same per-query order, same `legs`/`rrf`/`line`/`match` on all 120 queries;
118 of 120 responses are byte-identical once `timings_ms` is removed. The two
remaining differences are one digit in the 4th decimal of one hit's `cosine`
each, with that hit's rank unchanged, classified below as float precision and
excluded by name.

The probe corpus's 50-chunk tree could not have exposed a routing bug; this tree
does engage the depth-40 NL route (900 chunks ≥ 2 × 40, `judge_pairs` 40 on both
sides, `legs.lexical_state: "skipped"` on both), and the port lands in the same
configuration and the same order.

## Table

| | binary | port | banked (2026-11-20, `ship_cond_a1.json`) |
|---|---:|---:|---:|
| found@10 | **112/120** [0.874, 0.966] | **112/120** [0.874, 0.966] | 112/120 |
| top-1 | **66/120** [0.461, 0.636] | **66/120** [0.461, 0.636] | 64/120 |
| median `timings_ms.total` | 1051 ms | 1621 ms | 3410 ms (per-process) |
| mean wall per invocation | 1.65 s | 2.53 s | 3.41 s |

Brackets are Wilson 95 %. found@10 disagreements: 0 in either direction. top-1
disagreements: 0 in either direction.

The binary's found@10 matches the banked 112 exactly. Its top-1 is **66, not the
banked 64**; see "the top-1 delta" below. Per the brief the binary's own number
is the reference, and the port matches it exactly.

## Wall time

240 invocations (120 queries × 2 front ends), serial, warm daemon: **501.3 s**.
Per query the binary is faster because it opens potion in-process while the port
pages the potion scoring over the socket (static leg 592 ms vs 1097 ms median
components); the judge is the same daemon call on both sides (40 pairs).

## The two differences

Both are `cosine` on one hit, a 1-unit difference in the 4th printed decimal, on
a value that sits on a rounding boundary. Order, `rank`, `rrf` (6 dp), `line`,
`line_end`, `match.line`, `match.text`, `legs`, `bm25_state`, `est_seconds`,
`files`, `suppressed_same_file` and `skipped` are identical for both queries.

| query | field | binary | port |
|---|---|---:|---:|
| `q_t2c_full_retro_any_0474` | `results[0].cosine` | 9.0245 | 9.0244 |
| `q_t2c_full_retro_any_0482` | `results[1].cosine` | 8.7274 | 8.7273 |

Both hit lists, binary and port, are the same ten documents in the same order:

- `0474`: `…_00370, …_00372, …_00378, …_00377, …_00379, …_00374, …_00376, …_00649, …_00644, …_01411`
- `0482`: `…_00533, …_00538, …_00537, …_00531, …_00530, …_00535, …_00881, …_00105, …_00884, …_00102`

Reproduced three times per side: the binary gives 9.0245 / 8.7274 in all three
runs, the port 9.0244 / 8.7273 in all three. So it is deterministic per front
end, not noise, and both values straddle the same half-unit boundary
(9.02445 and 8.72735). 2 of the 1,200 printed cosines move; at a ~1e-6 uniform
difference on the logits, ~1-2 flips is the expected count, while a real content
difference in the pair text would move all ten cosines of the query and usually
the order with them.

Not re-derived here: with `cosine` printed to 4 dp, the underlying delta can only
be bounded at <1e-4. A higher-precision dump of one pair's logits from both front
ends would settle whether the difference is a uniform ~1e-6 (float32 accumulation
order in the daemon's judge batch) or confined to those two pairs. **This is
excluded from the parity verdict as a float's printed precision, and named rather
than dropped.**

## The top-1 delta from the banked run (66 vs 64) is the judge seat, not a regression

Two queries changed rank 2 → 1, both already found@10, so no found@10 movement:

| query | banked rank | today (burn) | today (`--infer-runtime ort`) |
|---|---:|---:|---:|
| `q_t2c_canonical_retro_any_0017` | 2 | **1** | 2 |
| `q_t2c_canonical_retro_any_0026` | 2 | **1** | 2 |

The banked `ship_cond_a1.json` was recorded 2026-11-20, before the GPU judge
became the default (2026-11-24). Today's default is hs1 on burn/Vulkan;
`--infer-runtime ort` reproduces the banked order on both queries, with the
neighbouring two candidates 0.007 and 0.08 apart in logit. The port reproduces
today's burn numbers, because both front ends call the same daemon resident.

## One non-ranking difference the comparison found

The binary builds the transient FTS leg on every query even when the router gives
it quota 0 (`fts` timing 44-69 ms on all 120); the port skips the build entirely
at quota 0 (`fts` 0 on all 120). The output is unaffected: `legs.lexical_state`
is `"skipped"` on both sides for all 120, and `bm25`/`bm25_state` match. This is
a ~50 ms/query cost in the binary, visible only in `timings_ms`, which is
excluded from the parity comparison by name.

## Staging, and how this was run

- Tree: the banked rule (`bench/locator-rust/coreb_gate.py` `load_coreb` /
  `write_tree`), one file per document at `<tree>/<language>/<code_id>.<ext>`,
  answer docs for the picked queries plus a top-up from untouched docs to
  `3 × 300 = 900` files. Reproduced at `/tmp/opencode/coreb/tree` and verified
  **byte-identical, all 900 files by sha256**, to the banked
  `/media/ray/data/scratch/coreb-locator-tree`.
- Queries: the banked 120-query sample, first 120 `language_constraint ==
  "none"` with a qrel on a doc we have, parquet order. No new sampling.
- Daemon: `egr serve --socket /tmp/opencode/coreb/d.sock --detach --no-warm
  --idle 300`, one explicit socket, stopped after the run; `EGR_SOCKET` set for
  both front ends so neither can reach the default socket.
- Both front ends run with default flags plus `--json --k 10 --detail snippet`.
  `timings_ms` is the only excluded key.

## Files

- `quick_parity.py` — the harness: stages the tree, checks the 120-query sample,
  runs both front ends per query, field-level diff with timing keys dropped,
  found@10 / top-1, JSON out.
- `results/quick_parity_v2603_t2c.json` — every query, both hit lists, every
  rank, both timings, the diffs.
- `results/quick_parity_errors.log` — zero failures (120/120 exit 0 on both).
