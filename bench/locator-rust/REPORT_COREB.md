# CoREB doc-level gate: NULL — the default stays OFF

**Verdict: `--locator` does not clear the gate. The default remains `off`.**
This is the gate doing its job: the probe corpus said `pick` was +2 found@10, and
on a corpus with an actual chunking population both live modes go **backwards**.

Pre-registered in `PREREG_COREB.md` before the run, including the decision rule
("moves the default only if higher AND beyond Wilson noise at this n").

## Setup

| | |
|---|---|
| data | `bench/coreb/release_v2603/`, text2code split |
| queries | **120**, the first `language_constraint == "none"` in file order (deterministic) |
| corpus | **900 docs** written to a temp tree (`/media/ray/data/scratch/coreb-locator-tree`) — the 120 queries' qrels docs plus a top-up so the tree is not trivially small |
| labels | `qrels` rel=2 = positive, rel=1 = same-problem hard negative; **no passage offsets** (checked) |
| metric | doc-group hit: the chunk at rank k belongs to a **rel=2 document** |
| binary | `/media/ray/data/scratch/egr-locator-target/release/egr` at commit `2004cf4` |
| chunking | 24.7 % of these docs exceed egr's 2000-char chunk cap, so multi-chunk docs are ~1 in 4 — 25× the probe corpus's rate |
| runtime | 280 s / 263 s / 363 s per arm; sequential, one model per process, under the sentinel |

## Results

| arm | found@10 | Wilson 95 % | top1 | Wilson 95 % | judged pairs |
|---|---:|---|---:|---|---|
| **`off` (shipped)** | **103/120** | [0.785, 0.910] | **64/120** | [0.444, 0.620] | 1.00× |
| `pick` | 102/120 | [0.775, 0.903] | **53/120** | [0.356, 0.531] | 1.00× |
| `maxsim-rrf` | 102/120 | [0.775, 0.903] | 61/120 | [0.420, 0.596] | 1.36–2× |

### Decision rule, applied

1. **Higher than `off`?** No. found@10 is **102 vs 103** for both arms and top1
   is **53** and **61** against 64.
2. **Beyond noise?** The intervals overlap almost entirely on found@10. On
   **top1** `pick`'s loss is larger than the band (53/120, upper bound 0.531,
   against off's point estimate 0.533) — so `pick` is not merely "not better",
   it is **worse on top-1 by more than the pre-registered noise band**.

**Verdict: do not flip the default.** `off` is bidirectionally better or equal.

## Why the probe corpus disagreed, and which corpus to believe

The probe corpus said `pick` moved three known queries forward hard (idx 40
15 → 2, idx 17 14 → 12, idx 9 20 → 13) and netted +2 found@10. CoREB says the
same mode costs 11 top-1 hits on 120 queries.

Three differences explain it, and all three point the same way:

1. **The probe sets are tiny and adversarial.** 50 queries, 3 long chunks. The
   queries `pick` wins on were *chosen* for the window saga; they are the cases
   where a located window addresses a known answer at a known offset. CoREB's
   120 queries are ordinary competitive-programming problem statements with no
   such structure.
2. **Doc-group grading is lenient in a way that favours `off`.** Any chunk of
   the right file counts, so a ranker that keeps the right FILE near the top but
   the wrong CHUNK first scores well. Rewriting a chunk's judged text into a
   32-token window makes the file's other chunks relatively stronger — which
   *should* help doc-group recall... and it does not. That makes the null
   stronger, not weaker.
3. **CoREB docs are code.** A 32-token window of a program is usually a function
   signature or a loop header; the head slice at least contains the imports and
   the problem's shape. The MaxSim locator has no lexical overlap to exploit
   (that is the BM25 lane's finding: `corr(BM25 pick, MaxSim pick) = 0.20`), and
   hs1's within-chunk preference is the same judge limitation measured at 6/9 in
   `REPORT_EQUALN.md` — here it has 120 chances to show up instead of 9.

**So the probe gain is real but not general.** It was measured on the corpus
that motivated the design; on a corpus with an ordinary chunk population the
same mechanism does not pay, and on top-1 it costs.

## What this does NOT invalidate

- The loader is correct: numerics gate cosine **1.000000000** vs the python
  reference (`REPORT.md` in this directory).
- The wiring is correct: three probe fixtures reproduce the banked ranks exactly
  (`88f4418`: 15→2, 14→12, 20→13).
- The probe numbers are what they are and are quoted in CLI.md as *probe*
  numbers.

What it invalidates is any suggestion that `--locator` should default on. It
ships as an **off-by-default experimental knob** with a documented null.

## Residuals

- **n = 120**, one release, one sample rule (first 120 `none` queries). Wilson
  bands reported above.
- **Doc-group grading is coarse**; a passage-level label set would be the real
  test and CoREB does not provide one.
- **One model-judged run per query per arm**, no seed variation — hs1 is
  deterministic, so this is fine, but it is one measurement, not a distribution.
- The probe corpus's +2 found@10 rests on 2 queries out of 48 and was always
  inside noise; this gate is the first measurement with enough n to say
  something, and it says no.

## Files

- `PREREG_COREB.md` — criteria, written before the run
- `coreb_gate.py` — the harness (real binary, doc-group grading, Wilson bands)
- `coreb_gate.json` — every arm, every per-query rank and judge-pair count
