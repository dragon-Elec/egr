# Budget packing: a NULL, and the reason is structural, not arithmetic

**Verdict: no packing arm clears the pre-registered gate. Report and stop — no
CoREB run, no Rust wiring.**

But the honest headline is not "packing does not work". It is:

> **The budget cannot bind on egr chunks.** `CHUNK_MAX_CHARS = 2000` ≈ 510
> tokens (`src/chunker.rs:20`), so a 600-token budget exceeds the size of almost
> every chunk the tool ever judges. **Only 6 of 1001 long candidates reached the
> budget**, and **922 of 1021 candidates packed the whole chunk as one span.**
> This lane did not test budget compression; it tested "judge the whole chunk",
> which was already measured as a null in `REPORT_WIDTH.md`.

Pre-registered in `PREREG_PACK.md` at commit **`a3e9c29`**, before any number.

## Probe arms (48 scored queries, banked A baseline)

| arm | top1 | top3 | found@10 | MRR | pairs/q |
|---|---:|---:|---:|---:|---:|
| **A (shipped)** | 36/48 | 40/48 | 45/48 | .8133 | 21.3 |
| P1-32 pack-free | **37/48** | 41/48 | 45/48 | **.8267** | 22.3 |
| P1-64 pack-free | 36/48 | 40/48 | 45/48 | .8092 | 22.3 |
| P2-32 head-anchored | **37/48** | 41/48 | 45/48 | .8257 | 22.3 |
| P2-64 head-anchored | 36/48 | 40/48 | 45/48 | .8096 | 22.3 |

Gate: found@10 ≥ 46 **and** top1 ≥ 36 **and** MRR ≥ .8133.

| arm | found 46? | top1 36? | MRR .8133? | verdict |
|---|---|---|---|---|
| P1-32 | **45 ✗** | 37 ✓ | .8267 ✓ | **FAIL** |
| P1-64 | **45 ✗** | 36 ✓ | .8092 ✗ | **FAIL** |
| P2-32 | **45 ✗** | 37 ✓ | .8257 ✓ | **FAIL** |
| P2-64 | **45 ✗** | 36 ✓ | .8096 ✗ | **FAIL** |

All four land at **45/48 found@10 — exactly the shipped baseline**, on both
grids, with and without head anchoring. Two of them gain a top1 and MRR
genuinely (P1-32: 36→37 top1, .8133→.8267), but the gate's recall leg fails
everywhere and the prereg forbids shopping for a variant afterwards.

## Why: the packing breakdown (the finding)

| arm | short → shipped slice | packed the WHOLE chunk | actually compressed |
|---|---:|---:|---:|
| P1-32 | 20 | **922** | 79 |
| P1-64 | 350 | 592 | 79 |
| P2-32 | 20 | 922 | 79 |
| P2-64 | 350 | 592 | 79 |

- kept tokens over the 1001 long candidates: **median 80**, p90 582, max 600
- **candidates that actually reached the 600-token budget: 6**
- P1 vs P2 merged ranges are **identical on 1953 of 2042** candidates — head
  anchoring is a no-op when nothing is being excluded, which is the arithmetic
  confirming the structural point rather than an independent result.

The budget only binds on chunks that exceed ~510 tokens, and egr's chunker caps
a chunk at 2000 chars *before* `quick` ever sees it. On this corpus 7 of 50
chunks exceed 600 tokens. **The mechanism under test needs chunks larger than the
tool produces.**

## What the printed example showed, end to end

Query 0 (`swapping a temporary ticket for permanent keys`), target
`auth_server.rs`, P1-32:

```
auth_server.rs   windows=13 selected=13 kept_tokens=213 spans=1 head=True
                 merged=[(0, 213)]
--- packed text, source-order check ---
// OAuth device flow: the client proves ownership of an account, then
// redeems a short-lived grant for long-lived credentials.
pub async fn exchange_grant(grant: &str) -> Result<Credentials> { … }
--- kept 213 tokens, 1 spans ---
```

Selection chose every window, merging collapsed them to `(0, 213)`, and the
reconstruction is verbatim source text in original order — the pack machinery is
**correct**; it simply had nothing to drop. The one genuinely multi-span case in
the sweep reaches **14 spans**, so the merge/reconstruct path is exercised, not
just the trivial one.

## Was the earlier BM25-pack result invalidated by this?

Partly, and the report should not over-claim in either direction:

- The earlier arm's **selector** was inert (AND-form FTS5 matched nothing), so
  its packed text was window 0 — that criticism stands.
- But with a *working* selector and a budget that cannot bind, packing lands on
  the same thing: the whole chunk. `REPORT_WIDTH.md` already measured
  whole-chunk judging at 45/48 found / 36 top1 / .8111–.8133 MRR.
- **So the earlier null was reached by accident and this one by construction, and
  they agree.** That is worth stating; it is not a vindication of the earlier
  harness.

## The honest limits

- **This corpus cannot answer the packing question.** 3 of 50 chunks over 110
  words, median chunk 82 tokens, chunker cap 510 tokens, budget 600. A fair test
  needs a corpus whose chunks exceed the budget — CoREB's 1744 code docs (median
  1280 chars, 24.7 % over the cap) come closer, but even there the cap is the
  binding constraint, so **the budget would have to be lowered** (e.g. 256
  tokens) for packing to be a different arm from whole-chunk judging.
- **A lower budget was NOT tested** because the prereg fixed 600 and forbade
  post-hoc variants. It is the obvious next experiment and it is named here
  rather than quietly run.
- n=48, and the effects that do appear (top1 36→37, MRR +.013) are inside noise.
- `max_pair_tokens` **979**, under the 2048 ceiling. Tokenizer `n==512` count
  **0** — no truncation trap.

## What I would do next, if the question is still worth asking

Run **one** pre-registered arm at a **256-token budget on CoREB** (where chunks
really exceed it), against the banked `off` baseline of 103 found / 64 top1.
That is the smallest experiment that makes the budget bind and therefore the
first one that tests packing rather than whole-chunk judging.

## Files

- `PREREG_PACK.md` — criteria, committed at `a3e9c29` before any number
- `pack.py` — selection (unique-token budget, merged ranges) + packing
  (source-order merge, reconstruction from original bytes)
- `run_pack_arms.py` — the sweep, with the printed pack example
- `score_pack_arms.py` — scoring + the packing breakdown
- `pack_arms.json`, `pack_score.json` — every arm, every per-candidate span plan
