# BM25 as the window selector: NULL. A lexical selector does not clear 45.

**Verdict sentence: NO — a BM25 selector does not give a loader-free path past
45 found@10.** Its best arm reaches **46 found but at top1 33** (below the 35
bar), and the registered FTS5 form reaches only **44** because on this corpus it
degenerates to a no-op. The loader-free ceiling of **45** stands.

## Provenance

| | |
|---|---|
| pre-registration | `PREREG_BM25.md`, written before any number |
| inference | **one** hs1 session, 6 arms × 1071 pairs = 6426 pairs, max pair **588** of 8192 |
| selector | sqlite3 **FTS5**, `tokenize='porter unicode61'` — the same engine/tokenizer as `src/quick/fts.rs`; no new dependency |
| window grid | **32 tokens / stride 16**, regenerated with `slice_width.plan_conditional` (verified: `cache.rs` 8 regenerated = 8 banked) |
| artifact | `hs-rerank-1:fa59a8798e868226:609d8f4c067cd395` |
| git | harness at `00a0d53` + this lane. **No `src/` change.** |
| runtime | Python ORT 1.27 replica; rank order transfers, ms do not |

## Arm table

| arm | top1 | top3 | found@10 | MRR | pairs/q |
|---|---:|---:|---:|---:|---:|
| **A (shipped)** | **36/48** | 40/48 | 45/48 | .8133 | 21.3 |
| pick32 *(needs loader)* | 35/48 | 41/48 | **47/48** | .8083 | 21.3 |
| RRF-maxsim *(needs loader)* | 36/48 | 41/48 | **46/48** | .8154 | 21.3 |
| **BM25-pick, registered AND form** | 35/48 | 39/48 | **44/48** | .7870 | 21.4 |
| BM25-pack, registered AND form | 33/48 | 37/48 | 44/48 | .7578 | 21.4 |
| BM25+static, registered AND form | 34/48 | 42/48 | 44/48 | .8003 | 21.4 |
| **BM25-pick, OR form (POST-HOC)** | 33/48 | 38/48 | **46/48** | .7648 | 21.4 |
| BM25-pick, AND form vs A (delta) | −1 | −1 | **−1** | −.0263 | — |
| BM25-pack, OR form (POST-HOC) | 32/48 | 36/48 | 44/48 | .7415 | 21.4 |
| BM25+static, OR form (POST-HOC) | 33/48 | 40/48 | **46/48** | .7753 | 21.4 |

### Why the registered form degenerated — predicted in the prereg, and it happened

`src/store/fts.rs`'s query form is every token as a PREFIX term, **AND**-joined.
That matches only a window containing *every* query token. Measured on the first
query's 11 multi-window candidates: **11 of 11 matched nothing**, so the
"argmax" fell through to a stable tie-break on window order — which is
**window 0, i.e. today's head slice**. `PREREG_BM25.md` recorded this risk
before the run and committed to reporting it rather than quietly switching the
query form; the OR arm is therefore labelled **POST-HOC** everywhere.

One consequence worth noting: `and-pick` at 44 found with top1 35 is *not* the
head slice exactly (MRR .7870 vs A's .8133), because short chunks still differ
and a few windows did match single-token queries (`"a"` matched, as the idx-17
excerpt shows).

## C1 — quality bar

Needs found@10 **≥ 46 at top1 ≥ 35**. Best registered arm: 44/35. Best post-hoc:
46 found at **top1 33**. **NULL — no BM25 arm clears the bar.** Per the prereg,
no further variants were tried (no other k, no other budget, no other pack
order).

## C2 — the three recall losses (A ranks 20 / 14 / 15)

The survey's prediction was that BM25 **no-ops the paraphrase queries**. It is
**confirmed, and worse than a no-op**: on the registered form the selector
cannot pick a different window at all.

| idx | arm | rank | window | matched terms | 10-word excerpt |
|---|---|---:|---|---|---|
| 9 | and-pick | 21 | 0/1 | `[]` | `#!/usr/bin/env bash set -euo pipefail IMAGE=...` |
| 9 | or-pick | 22 | 0/1 | `[]` | same (whole file is under one window) |
| 17 | and-pick | 10 | 0/61 | `['a']` | `r _a15=function(e){var t=e&&e.__esModule?...` |
| 17 | or-pick | **8** | 25/61 | `['a']` | `_a18=function(e){var t=e&&...` |
| 40 | and-pick | **1** | 0/46 | `[]` | `[ 0.000000] Linux version 6.8.0-45-generic...` |
| 40 | or-pick | 3 | 0/46 | `[]` | same boot header |

Three readings, all worth stating:

- **idx 9 is unfixable by any selector here** — `deploy.sh` is a 25-word file, one
  window, so there is no choice to make. Its rank moves only because *other*
  candidates' texts change.
- **idx 17 improves (14 → 8) on the OR form**, and the window it picked
  (#25/61) is in the minified bundle. But the only query token that matched is
  **`"a"`** — an artefact of prefix matching a one-letter token. That is a lucky
  landing, not lexical understanding.
- **idx 40 jumps to rank 1 on the AND form** — and the window it picked is
  **window 0, the Linux boot header**, which contains no `USB disconnect` line.
  It wins because hs1 likes that chunk's text once the *other* 22 candidates are
  re-sliced, not because BM25 found the answer. `or-pick` gives 3 with the same
  window. **Both are the corpus-reordering effect, not localisation.**

## C3 — do BM25 and MaxSim select the same windows?

**No: 19.7 % (AND) / 26.9 % (OR) agreement** on multi-window candidates
(91/461 and 124/461). So BM25 is **not** a free approximation of the loader —
they are different instruments, which is exactly why the arm was worth running.
But different is not better here: the divergence costs top1 (35 → 33) and does
not buy recall past 45 in the form that could ship.

## C4 — latency (selection only, isolated and re-measured)

| operation | ms/query (≈190 windows) |
|---|---:|
| FTS5 build + BM25 score, AND | **1.11** |
| FTS5 build + BM25 score, OR | **1.21** |
| potion mean-pool over all windows (the ensemble leg) | ~5.0 |

BM25 selection is **~1 ms per query** — effectively free, and it is the one part
of this that transfers to Rust with zero new dependencies. The ensemble arm is
the only one paying for a second static pass.

(The harness's own `timings_s` shows 373–838 ms/q, but that bucket also includes
the hs1 `score_pairs` call; the isolated numbers above are the honest selection
cost and the report uses those.)

## C5 — truncation

`max_pair_tokens` **583 (AND) / 588 (OR)** of 8192, the pack arm included. Chunk
tokenizer assertion `n==512` count **0**. Nothing truncated.

## Why EviRerank's result does not transfer here

The paper's setting is **TREC DL passages**: long documents, many blocks, and a
selector choosing among blocks of one document. This corpus has **3 of 50 chunks
over 110 words**, and the median chunk is 36 words — so for 579 of 1021
candidates there is no window choice to make, and for most of the rest the
"windows" are 32-token fragments of a 60–80-word file. A block selector needs
blocks. **The same corpus limit that made every width and windowing arm land on
noise also removes the regime where BM25 selection is documented to work.**

## What this adds to the accumulated picture

| loader-free attempt | found | top1 | verdict |
|---|---:|---:|---|
| wider slices S150–S400 | 45 | 36 | no width wins (`REPORT_WIDTH.md`) |
| blend-pmean | 46 | 35 | MRR .8043 (`REPORT_BLEND.md`) |
| RRF-pmean | 45 | 32 | `REPORT_RRF_PMEAN.md` |
| RRF-static | 44 | 26 | `REPORT_RRF_PMEAN.md` |
| **BM25-pick (registered)** | **44** | 35 | this report |
| **BM25-pick (OR, post-hoc)** | **46** | **33** | this report |
| **BM25+static (OR, post-hoc)** | **46** | **33** | this report |

Two arms now reach 46 found without a loader — and both pay **3 top-1 hits**
(36 → 33) to get there, which is a worse trade than `pick32`'s (−1 top1 for
+2 found). **The loader-free ceiling is still 45 found at top1 36, i.e. shipped
arm A.**

## Files

- `PREREG_BM25.md` — criteria; includes the pre-recorded warning that the AND
  prefix form would degenerate, and the commitment not to switch forms silently
- `bm25_arms.json` — every arm's metrics and pair counts
- `run_bm25_arms.py` — harness (FTS5 selector, three arms, one session)
- `score_bm25_arms.py` — scoring, movement table, C3/C4
- raw runs: `bm25_and.json`, `bm25_or.json` (post-hoc)
