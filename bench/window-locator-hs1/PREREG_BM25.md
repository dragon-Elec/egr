# Pre-registration: BM25 as the window selector

Written **before** any ranking number exists.

## Why this arm

EviRerank (arXiv 2411.06254), TREC DL'19/23: a **BM25 block selector ties a
cross-encoder selector** (0.744 vs 0.743 nDCG@10) at a fixed token budget, and
both beat window-max (MaxP 0.643). MaxP is dominated everywhere.

Every selector tried in this directory so far has been **semantic**: potion
mean-pool (`REPORT.md` B110/B220, `REPORT_WIDTH.md`), per-token MaxSim
(`REPORT_MAXSIM.md`, `REPORT_BIAS.md`, `REPORT_EQUALN.md`). A lexical selector
fails differently, and — the reason this arm matters — **it is the only
selector family that needs no per-token table loader**: FTS5/BM25 already ships
in the binary (`src/quick/fts.rs`, transient FTS5 with `porter unicode61`), and
`rusqlite` is a direct dependency.

Banked references, same 50 queries / 48 scored / hs1 judge:

| arm | top1 | top3 | found@10 | MRR | loader? |
|---|---:|---:|---:|---:|---|
| A shipped | 36/48 | 40/48 | 45/48 | .8133 | no |
| pick32 | 35/48 | 41/48 | **47/48** | .8083 | **YES** |
| RRF-maxsim | 36/48 | 41/48 | **46/48** | .8154 | **YES** |
| best loader-free so far | 36/48 | 40/48 | 45/48 | .8133 | no |

No loader-free arm has ever exceeded 45 found@10.

## Implementation choices, fixed now

- **BM25 via sqlite3 FTS5**, `tokenize='porter unicode61'` — deliberately the
  same tokenizer `src/quick/fts.rs` uses, so a win here is reproducible in Rust
  with zero new dependencies. One transient in-memory index per query over that
  query's window texts, which mirrors `quick`'s real transient-FTS path.
- **Query form: `fts_query()` semantics** — every alphanumeric token quoted as a
  PREFIX term, AND-joined (`"tok"*`), exactly `src/store/fts.rs`.
  **Consequence recorded now:** an AND of all query terms returns nothing when
  any term is absent from a window, so most windows will score 0 and the
  selector will effectively be "windows containing the most query terms, then
  by BM25". If that degenerates to a tie-break on original order, that is the
  finding and I will say so rather than quietly switching to OR.
- **Window grid: 32 tokens, stride 16** — identical to the MaxSim lanes, so the
  only variable is the selector. Regenerated with
  `slice_width.plan_conditional(body, 32, loc)`; the bank's window counts were
  verified to match (`cache.rs`: 8 regenerated, 8 banked).
- **Short chunks** (≤ word floor 40, or fits one window) = whole chunk, exactly
  today's behaviour. That is what makes N equal: one draw per candidate.
- Pack budget for arm 2: **600 tokens of window text**, packed in ORIGINAL TEXT
  ORDER (EviRerank's shape), one draw.

## Arms

| arm | selection | draws |
|---|---|---|
| **BM25-pick** | argmax BM25 window per candidate | 1 |
| **BM25-pack** | top BM25 windows, re-ordered into original text order, packed to 600 tokens | 1 |
| **BM25+static** | argmax over mean of (BM25 rank, potion mean-pool rank) | 1 |

## Criteria

**C1 — quality.** BM25-pick or BM25-pack must reach found@10 **≥ 46** at top1
**≥ 35** to be a loader-free replacement for the pick32-class gain. **45 = null:
report and stop**, no variant shopping (no OR-query retry, no other k, no other
budget).

**C2 — movement on the three recall losses (idx 9 / 17 / 40).** The survey's
prediction is that BM25 **no-ops the paraphrase queries**, because a lexical
selector cannot bridge a vocabulary gap. Confirm or refute **per query**, with
the selected window's 10-word excerpt and the query terms it actually matched.

**C3 — leg-leg Spearman** between the BM25 window rank and the MaxSim window
rank, where both exist. This answers the loader question directly: **if they
select the same windows, BM25 is a free approximation of the loader; if not,
they are different instruments** and BM25's independence is the interesting
part.

**C4 — latency.** Per-query selection cost in ms. BM25 over ~100 short windows
should be sub-millisecond; confirm rather than assume.

**C5 — no truncation.** `max_pair_tokens` reported; the pack arm should sit near
700 of 8192. Tokenizer `n==512` count asserted 0 on load.

## Method

- One hs1 session, three arms sequenced inside it (the texts differ, the session
  does not). Pair counts reported per arm.
- Dry run ONE query first: print the selected window, its BM25 terms, and the
  logit, and inspect before looping.
- `free -m` and `pgrep -f python3` before the load; **wait on a bounded loop if
  a foreign ORT session is resident** (another lane may be running jina-tiny).
  One model session per process; reap after.
- Reuse `judge_hs1.py`, `potion_static.py`, `locator_maxsim.py`,
  `slice_width.py`, `pools.json`, `bias_bank.json`. No src/ change.
