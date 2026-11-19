# Whole-file judge input: both corpora FAIL the recall gate — a null, confirming dilution

**Verdict: no arm passes. Both corpora fail on found@10, so the token-limit
question is closed at 140, 510, and whole-file. No Rust wiring.**

Pre-registered in `PREREG_WHOLEFILE.md` (commit **`3bcc386`**) before any
inference, including the distribution that predicted this outcome and the
forbidden moves that stop me from chasing it.

## Token distribution (measured first, `wholefile_dist.json`)

| corpus | unit | n | median | p90 | max | >510 | >2048 |
|---|---|---:|---:|---:|---:|---:|---:|
| probe | file | 42 | 78 | 263 | **5784** | 3 | 1 |
| probe | **per candidate** | 1071 | 82 | 1260 | 5784 | 173 | **57 (5.3 %)** |
| CoREB | file (= doc) | 900 | 254 | 673 | 1469 | 171 | **0** |

Both predictions from the distribution held exactly: **CoREB had zero files over
2048**, so W1 and W2 are the same arm there (confirmed by identical numbers), and
**the probe had 57 fallbacks**, matching the measured **57/1071**.

## Probe (48 scored queries, banked A baseline)

| arm | top1 | top3 | found@10 | MRR | top1 gains/losses vs A | McNemar p |
|---|---:|---:|---:|---:|---|---:|
| **A (shipped)** | 36/48 | 40/48 | **45/48** | .8133 | — | — |
| W1 whole-file | **37/48** | 39/48 | **43/48** | .8088 | 2 / 1 | 1.000 |
| W2 head-2048 | **37/48** | 39/48 | **43/48** | .8061 | 2 / 1 | 1.000 |

**Gate (`found@10 ≥ 46` AND `top1 ≥ 36`): FAIL.** found@10 **43 < 46** for both
arms. Top-1 passes (37) but on 2 gains and 1 loss, which is indistinguishable
from chance at p = 1.000.

Note the direction: whole-file judging **loses two found@10** against the
shipped slice while gaining one top-1. That is the dilution prediction in its
plainest form — the right file surfaces slightly more often at rank 1, and two
documents that were in the top 10 leave it.

## CoREB (n = 120, banked `off` baseline)

| arm | found@10 | Wilson 95 % | top1 | Wilson 95 % | gains/losses vs off | McNemar p |
|---|---:|---|---:|---|---|---:|
| **`off` (banked)** | **103/120** | [0.785, 0.910] | 64/120 | [0.444, 0.620] | — | — |
| W1 whole-file | 103/120 | [0.785, 0.910] | **70/120** | [0.494, 0.668] | 12 / 6 | **0.238** |
| W2 head-2048 | 103/120 | [0.785, 0.910] | **70/120** | [0.494, 0.668] | 12 / 6 | **0.238** |

**C1 FAIL**: found@10 must **exceed** 103 and is **exactly equal** — bands are
identical by construction. **C2 PASS** (70 ≥ 64).

`max_pair_tokens` **1963**, under the 2048 guard; truncation counts **0** for
both arms on CoREB (no file reaches the ceiling).

**W1 and W2 are numerically identical on CoREB** (103/70, same per-query ranks),
which is the distribution prediction confirmed: no file exceeds 2048 tokens, so
the fallback never fires and "whole file" *is* "first 2048 tokens".

## The top-1 signal, treated honestly

Both corpora show the same shape: **found@10 flat-to-worse, top-1 up** (probe
36→37, CoREB 64→70, +6 net with 12 gains and 6 losses).

- **McNemar p = 0.238 on CoREB, p = 1.000 on the probe.** Not significant.
- It is the same churn signature the packing lane produced (+5 net, p = 0.38):
  a wider judge text reshuffles the top of the list and nets a small positive
  that a paired test cannot distinguish from noise.
- It is consistent across two corpora and two arms, which is *suggestive* — and
  it is exactly the kind of consistency that would be worth one pre-registered
  follow-up if a top-1-weighted objective ever mattered. **It is not evidence
  here**, and the gate was on found@10.

## Why it fails — the dilution prior confirmed

The stated prior was dilution: a 5784-token file's answer line is a smaller
fraction of the judge's input than the same line in a 110-word slice. The data
fits:

1. **Recall drops on the probe** (45 → 43) where files are short enough that
   whole-file is a real change: median file 78 tokens, so most candidates are
   judged on text only modestly larger than the slice, and it still loses.
2. **CoREB recall is exactly flat** (103 = 103) where the change is largest:
   median file 254 tokens vs a ~150-token slice. Adding ~100 tokens of imports
   and declarations neither helps nor hurts recall — it only reorders the top.
3. **`W2` (the file's real opening — imports, decls, `main`)** is the arm the
   packing report predicted would recover identity context. It does not: on
   CoREB it is indistinguishable from W1, and on the probe it is 0.0027 MRR
   *worse* than W1.

So "the judge needs more identity context than 510 tokens" is **false on this
evidence**. What the judge needs is the passage, and more text around it dilutes
rather than informs.

## Candidate-set parity, checked

- CoREB: my union is **15 candidates on every one of the 120 queries, total
  1800 — identical per query to the banked `off` pair count (median 15, total
  1800)**. The arms rank exactly the candidates the baseline ranked.
- Probe: 25 candidates/query from `pools.json`, same pools as every prior arm.
- **One confound, declared**: whole-file judging scores same-FILE candidates
  identically, so 113 of 1071 probe candidates (44 of 50 queries) are ties
  broken arbitrarily by input order. That reduces the effective candidate count
  on the probe and is part of why probe recall falls; it is a property of the
  arm as specified ("map each candidate chunk to its parent file"), not a
  harness bug.

## Digest status

`ceremony::document_digest` is **untouched**, and must stay so: judge-input text
is exempt by design — the judge embeds nothing into an index. `quick` persists
nothing, so no judge-input experiment can make an index stale (the same rule as
`--rerank-slice-words` and `--union-cap`; `src/ceremony.rs` and memory #3147).
No `src/` change was made in this lane at all.

## The token-limit question, closed

| region | measured | result |
|---|---|---|
| 140 tokens (110 words) | `REPORT_WIDTH.md` | 45/48 found — the shipped baseline |
| 510 tokens (whole chunk, chunker cap) | `REPORT_WIDTH.md` | 45/48 found, null for both judges |
| 256-token selection (packing) | `REPORT_PACK_COREB.md` | 102/120 vs 103, null |
| **whole file / 2048-token head** | **this lane** | **43/48 probe, 103/120 CoREB — worse or equal** |

**Four widths, two corpora, one conclusion: the shipped head slice is the best
judge input measured, and widening it does not pay.** The width axis is closed.

## Residuals

- **n = 48 (probe) / 120 (CoREB)**, one release each; Wilson bands and McNemar
  reported above.
- The probe's 43 vs 45 is 2 queries and would not be significant on its own; it
  is the *direction* across both corpora plus the CoREB top-1 churn that makes
  the pattern readable, not any single number.
- The 2048 ceiling was enforced in the harness (the python judge has no cap;
  `infer::score_all` does), and **the enforcement fired 57 times on the probe and
  0 times on CoREB** — so the probe's W2 is partly "first 2048 of a long file",
  which is the shipped guard doing its job, not a harness artifact.
- Wall time: probe **186 s**, CoREB **464 s**, one hs1 session per corpus.

## Files

- `PREREG_WHOLEFILE.md` — criteria and forbidden moves, committed at `3bcc386`
- `wholefile_dist.json` — the token distribution, measured before inference
- `run_wholefile_arms.py` — harness (enforces the 2048 shipped ceiling explicitly)
- `wholefile_probe.json`, `wholefile_coreb.json` — every query, rank, fallback
- `wholefile_probe.err`, `wholefile_coreb.err` — progress and the printed example
