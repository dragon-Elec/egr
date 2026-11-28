# Stage-1 improvement list — cheap first

One list, ordered by cost. Every item names its evidence, its price, whether it
forces an index rebuild, and the gate that decides whether it ships.

The list exists because stage 1 has two lossy gates and only one of them has been
measured: the candidate union (measured — depth 40 recovered 9 of 17 CoREB
misses) and the text each candidate carries (never measured). Items below attack
the second.

## How to read an item

- **Evidence** — `strong` = peer-reviewed with a method section; `medium` = a
  vendor or notebook benchmark; `weak` = mechanism only, nobody measured it.
- **Rebuild** — does it change the bytes of a chunk. If yes, every index must be
  rebuilt and the digest moves.
- **Gate** — the bar agreed BEFORE the arm runs. Results that do not clear it are
  reported as null, not retried until they look better.

Gate protocol (used by every item unless stated):

| piece | value |
|---|---|
| probe corpus | 50 queries, `probe/corpus`, expected_path labelled |
| CoREB | 120-query sample of `v2603 T2C`, graded qrels |
| primary | **found@10** (recall) — a header mostly changes union membership |
| secondary | top-1, and the distractor stratum separately |
| baseline | re-measured at HEAD, in the same session as the arm |
| ship bar | found@10 improves, top-1 does not fall, distractor stratum not worse |
| kill | no improvement at n=50 **and** no improvement at n=120 |

---

## Tier 0 — measure before changing anything (hours, no code)

| id | what | evidence | cost | why first |
|---|---|---|---|---|
| **E0.1** | Re-measure the baseline at HEAD: probe + CoREB. | — | 1 h | the embedder seat changed to burn/Vulkan on 2026-11-27; `vectors.bin` now holds f32, not int8. Every banked number may have moved and nobody has re-run the gate. |
| **E0.2** | Audit what text each leg sees: static, FTS5, judge slice. | — | 1 h | Snowflake found *global document context* is the largest single gain. We may already inject the path in one leg and not the others. Read, do not guess. |
| **E0.3** | Count the prize: fraction of chunks whose first line is mid-statement, per language, and how many have an enclosing symbol. | — | 2 h | sizes Tier 2 before it is written. If 2% of chunks lose identity, Tier 2 is not worth a day. |

E0.3 needs a parser, so it borrows E2.1's tree-sitter dependency in dry-run mode.
That is the only ordering exception in this table.

**E0.2 measured 2026-11-27, `quick` only: the path is absent from all three legs.**
Static embeds `c.body` alone (`pyegr/quick_run.py:412`); FTS5 indexes one `body`
column (`:472`, `:485`) while `path` lives in the sibling `chunks` table used for
attribution; the judge slice is `slice_words(chunks[i].body)` (`:694`) and the
hs1 carrier is one `query` plus documents (`pyegr/wire.py:124-130`). The
`--judge embedder` arm is the only one that passes a path, and its title is the
constant `EGR_DOC_TITLE` (default `"file"`), not the candidate's. So E1.1 is
unclaimed in every leg, and on `quick` it needs no rebuild because nothing is
persisted.

---

## Tier 1 — hours, no parser, no new dependency

| id | change | evidence | rebuild | gate |
|---|---|---|---|---|
| **E1.1** | Put file path + repo name + doc title into the text the **static** leg scores, and confirm FTS5 sees it. | strong (Snowflake: largest single gain; NAACL 2024: repo+path closes the lexical gap) | yes | found@10 up; if only this lands, keep it |
| **E1.2** | Add a `header` column; concatenate `header \|\| body` at embed time; FTS5 indexes both. Body untouched. | strong (headers help dense **and** BM25) | yes, but a no-op until headers exist — verify byte-identical output first | must be a verified no-op |
| **E1.3** | Reserve 15-40 tokens of header budget inside the 2,000-char cap. | medium (both implementations warn expansion happens *after* the limit; our models truncate silently at 2,016) | no | preflight refuses instead of truncating |
| **E1.4** | Query-side title injection: put the candidate's own title chain into the query for that candidate only. | weak (named but **untested** in 2608.00824) | **no** | found@10 up with zero rebuild — cheapest A/B on the list |
| **E1.5** | Judge several chunks per file, then cut back to the cap after scoring. | ~~medium~~ **measured 2026-11-27: premise false** | no | **DEAD** — the current tree already sends an unlimited number of chunks per file to the judge (`judge_per_file` defaults to 0, `pyegr/quick_run.py:691`). Capping it at 1 costs 1 found + 1 top-1 on probe and 1 top-1 on CoREB. Measured: 46/49 → 45/49, 36/49 → 35/49, for −93 pairs. |
| **E1.6** | `--no-header` arm switch on every verb. | — | no | required so an A/B runs on one binary instead of two builds |
| **E1.7** | Re-test the BM25 quota for sentence queries, only if E1.1 changes the indexed text. | medium (measured identical on CoREB **before** context injection) | no | any gain at all; likely still null |

E1.4 is blocked structurally, not by choice: the judge takes **one query per**
batch (`pyegr/quick_run.py:514`, `ScoreRequest.query` at `pyegr/wire.py:124`), so
per-candidate query text would mean N single-pair calls — a different cost shape
and a confounded metric. Parked until the wire carries a per-candidate string.

### Measured scope (E0.2, 2026-11-27)

The file path is absent from **all three** legs of `quick`:

| leg | site | text |
|---|---|---|
| static | `pyegr/quick_run.py:412` | `[c.body for c in page]` |
| FTS5 | `pyegr/quick_run.py:485` | `INSERT INTO chunks_fts(rowid, body) … c.body` |
| judge | `pyegr/quick_run.py:694` | `slice_words(chunks[i].body, …)` |

That makes **E1.1 the first arm to run**, and on `quick` it needs no rebuild at
all: nothing is persisted, so the text can change per call.

**E1.5 measured 2026-11-27 — the premise is false, and the arm is dead.**`quick` already hands every chunk in the union to the judge (`_union_order`
dedupes by chunk id only) and `cap_paths` runs *after* scoring
(`pyegr/quick.py:356`), so `dmesg.log`'s two chunks are both judged (probe idx
40/41, 25 pairs). `EGR_JUDGE_PER_FILE` therefore stages the failure the item
describes rather than fixing one: probe 46/49 → **45/49** found@10, 36/49 →
**35/49** top-1 at 1,121 → 1,028 pairs; CoREB 66/112 → **65/112** top-1 at
4,800 → 4,692. `=2` is a null on both. Kept only as an arm switch, default off.

**E1.1 measured 2026-11-27, `quick` only, `EGR_CONTEXT`.** The path is missing
from all three legs (E0.2) and `quick` persists nothing, so this ran without a
rebuild. `path+title` is the best arm and still does not ship: CoREB found@10
112/120 → **115/120** (+3, all in `abbreviated`) with top-1 flat at 66/120;
probe found@10 46/49 → **45/49** (idx 0, semantic, rank 6 → 11) with top-1
36/49 → **37/49**. `path` alone additionally costs a CoREB top-1 (66 → 65).
The probe lexical stratum is 24/24 in every arm, so the gain is not literal
matching; the mechanism is the judge logit (idx 0: hs1 logit −6.72 → −8.11 with
the static vector rank unchanged at 3) plus a small FTS IDF shift (`rs`/`lib`
now appear in every row). Open question for the next arm: the recall gain is
real but small and concentrated in short queries, while the top-1 cost is in
paraphrase — prefixing only the STATIC and FTS legs, and leaving the judge
slice raw, is the untested split.

**E1.1 split measured 2026-11-28, `EGR_CONTEXT_LEGS` (`path+title` in every
row).** The split answers the open question: **the CoREB recall gain is the
STATIC leg's alone, and static+fts clears both gates.**

| legs | probe f@10 | probe top-1 | CoREB f@10 | CoREB top-1 |
|---|---|---|---|---|
| `off` | 46/49 | 36/49 | 112/120 | 66/120 |
| `static` | 46/49 | 36/49 | 115/120 | **67/120** |
| `fts` | 46/49 | 36/49 | 112/120 | 66/120 |
| `static+fts` | 46/49 | 36/49 | 115/120 | **67/120** |
| `all` | **45/49** | 37/49 | 115/120 | 66/120 |
| `judge` (probe only, diagnostic) | 46/49 | 37/49 | — | — |

Ship shape: `EGR_CONTEXT=path+title EGR_CONTEXT_LEGS=static+fts` — probe gate
(≥46 and ≥36) and CoREB gate (≥112 and ≥66) both clear. `all` fails the probe
found gate by one, so it cannot ship.

**Which leg carries the recall: `static`.** `fts` alone reproduces **0** of the
+3 (0/50 and 0/120 path lists differ). So the gain is not the IDF shift and
E2.5 (IDF/SIF weighting) is **not** the cheaper route to it; the mechanism is
the static embedding seeing the directory and file name. The FTS leg is
measured-neutral on both corpora (identical path lists to `static` on all 170
queries) and is kept because it makes a path token searchable at all (`lib`:
0 → 10 rows, `lib/retry.rs` first for `retry`).

**The IDF shift, quantified.** A df=1 content token loses bm25 in proportion
to the prefix's token count: `maxUnavailable` −0.87% / −1.16% / −1.73% at 1 / 2
/ 4 path components (`backoff` −0.48…−1.02%, same monotone shape); tokens with
df 2-6 gain slightly (`workstation` +0.36…+0.66%, `localStorage`
+0.64…+1.24%), because average row length grows while their df does not. The
relative shift is **constant** as rows double (50 → 100 → 200 rows: −1.16% each
at depth 2), so it scales with prefix length and NOT with path count.
`bench/stage1/idf_shift.py` is the harness; `bench/stage1/results/idf-shift.txt`
the output.

CoREB moves (`static+fts` vs off): +3 recall i0 None→3, i59 None→4, i95
None→2; +1 top-1 i37 2→1; costs i43 2→3, i54 2→3, i104 3→4, none crossing a
gate. Strata: `abbreviated` 88/56 → 90/57, `full_description` 24/10 → 25/10.
The `all` arm loses two `full_description` top-1 (i106 1→2, i117 1→2), which
is where its 67 → 66 comes from.

Probe down-moves: `static`/`static+fts` rerank i9 20→21 and i42 6→7 (still
found, neither top-1). `all` moves the judge on 10 semantic queries for net +1
top-1 and loses i41 (dmesg) at 9→11; `judge` alone puts it at 10, and `all`'s
static-cosine shuffle inserts `lib/queue.rs` ahead of it. So the probe found
loss is the two prefixes stacking on a 10/11 boundary query, not either leg
alone. **The crossing query is not stable across sessions** — the previous
round lost idx 0 at 6→11, today idx 0 is 6→9 and the loss is i41 — so judge
the arm on the aggregate gate, not on a recalled single query.

`off` is byte-identical: 50/50 probe and 120/120 CoREB envelopes match the
unset arm with `timings_ms` removed (`bench/stage1/envelope_parity.py`), and
all 170 path lists match the previous session's off arm.

---

## Tier 2 — one day each, tree-sitter

**E2.1 measured 2026-11-28, `quick` only, `EGR_HEADER` — NULL in both phases,
and the reason is corpus shape, not the mechanism.** The knob exists
(`pyegr/symbol_header.py`, default `off`, committed); the gate does not clear.

What the arm changes: each chunk's static+FTS text is prefixed with the
declarations that contain it — outermost first, 4 spaces per level, the
declaration text from the source so parameters and return types survive
(`Nugine/astchunk` `build_contextual_text`'s layout), `symbol+imports`
adds one `imports: a, b` line. The judge slice stays raw: E1.1 already measured
the judge prefix costing top-1, so `EGR_HEADER` has no leg knob. Dedupe drops a
frame whose declaration is already the chunk's first line; the header spends
the chunker's 2,000-char cap (the body is clipped, and a header that cannot fit
is dropped whole, so nothing is silently truncated).

**The prize, counted (`bench/stage1/header_census.py`, = E0.3):**

| corpus | chunks | with a header | no scope (chunk starts line 1) | deduped | no grammar | long line | parse failed |
|---|---|---|---|---|---|---|---|
| `probe/corpus` | 50 | **0 (0.0%)** | 11 | 9 | 23 | 7 | 0 |
| CoREB tree | 1,090 | **132 (12.1%)** | 655 | 243 | 0 | 0 | 60 |

The probe corpus cannot answer this question: its largest code file is **16
lines**, every file is one chunk starting at line 1, so no chunk ever begins
mid-scope and the header is the identity on all 50 queries (pinned: 0/50 path
lists differ). CoREB is the only measurable corpus, and on it 132/1090 chunks
(12.1%) are reachable, inside 36/120 queries that have a relevant doc with a
header-bearing chunk. `ruby` was added as a 7th grammar only because it is
176/900 CoREB files; without it 20% of the corpus would read as `no_grammar`.

**Phase A (shipped constraints, k=10, unions 25-40):**

| arm | probe f@10 | probe top-1 | CoREB f@10 | CoREB top-1 |
|---|---|---|---|---|
| `EGR_HEADER=off` | 46/49 | 36/49 | 112/112 | 66/112 |
| `symbol` | 46/49 | 36/49 | 112/112 | 66/112 |
| `symbol+imports` | 46/49 | 36/49 | 112/112 | 66/112 |

Not a dead pipeline: on CoREB `symbol` changes **10/120 top-10 path lists**
(order churn, zero rank changes), and `symbol+imports` changes 10/120 with 3/120
differing from `symbol`. The header IS in the ranking; no answer crosses a
gate boundary. `symbol` and `symbol+imports` are indistinguishable (0 rank
changes either way), so the imports question is a null on both corpora.

**Phase B (union uncapped: `--static-depth 200 --union-cap 200`; the CLI refuses
`>200` — "above 200 the union grows without the rerank's 28-slot design
budget").** 200 candidates per query cost 24,000 judge pairs instead of 4,800
and 2,083 ms instead of ~1,624 ms on one query (1.28×), so this was cheap to run
in full:

| arm | probe f@10 | probe top-1 | CoREB f@10 | CoREB top-1 |
|---|---|---|---|---|
| `off` | 46/50 | 36/50 | 117/117 | 66/117 |
| `symbol` | 46/50 | 36/50 | 117/117 | 66/117 |
| `symbol+imports` | 46/50 | 36/50 | 117/117 | 66/117 |

The widened union recovers 5 CoREB answers as candidates (112 → 117 scored) and
moves nothing else — with the header on, still 117/117 and 66/117. **The 40-slot
cap was not hiding a gain.**

**Composed with the shipped context shape** (`EGR_CONTEXT=path+title
EGR_CONTEXT_LEGS=static+fts`, CoREB): `off` 115/115 found, 67/115 top-1;
`symbol` **113/113 found, 67/113 top-1** — two answers (i0, i95) leave the
candidate set entirely and four ranks move. The symbol header *costs* recall on
top of path+title, which is the same shape E1.1 measured for `all` (a second
prefix stacking on a boundary query).

**Cost:** parsing 900 files per query (once per file, not per chunk) adds
~225 ms to the CoREB mean (1,625 → 1,850 ms, 1.14×); `EGR_HEADER=off` never
imports tree-sitter, so the shipped path is unchanged.

**Byte identity:** `EGR_HEADER=off` is 50/50 probe and 120/120 CoREB envelopes
identical to the unset arm (`timings_ms` removed), and this session's `off` arm
reproduces the previous session's `legs-off` arm 0/120 path-list drift
(`bench/stage1/results/parity-{probe,coreb}.{json}`, `hdr-off-*`).

**Verdict: null, keep `off`.** The mechanism works and is observable, but a
header only changes 12% of CoREB chunks and 0% of probe chunks, and at 12% it
neither adds nor removes an answer until it is composed under a path prefix,
where it removes two. The next arm that could move this number is a corpus or a
chunker change that puts more chunks mid-scope (E2.4 merge, or a shorter chunk
target), not a header variant — do not retry `EGR_HEADER` on these 170 queries.

**Format contradiction, named:** this doc's row and the reference note say to
transcribe astchunk's `'''`-fenced block, while the assembly spec for this arm
says the text is `[path] [title] [scope chain] [body]`. Implemented without the
fence so it composes with `EGR_CONTEXT` (a fence around only part of the prefix
reads as two headers). The transferable facts were kept: 4 spaces per level,
declaration text not a bare name, outermost first. A fenced variant needs its
own arm, not an assumption.

Dependency: `tree-sitter` + `tree-sitter-language-pack` (prebuilt wheels). No AST
engine of our own. Take the formatter logic from `Nugine/astchunk`
(`ContextualFormatter`) and `yilinjz/astchunk` (`chunk_expansion`); do **not**
take their chunker — our boundaries are inside the digest.

| id | change | evidence | rebuild | gate |
|---|---|---|---|---|
| **E2.1** | Scope chain per code chunk: walk `node.parent` to scope nodes, include **parameters**, include **imports** for methods, dedupe when the chunk already starts at the declaration. | strong for the mechanism (cAST/astchunk, code-chunk); the header alone is unmeasured in any paper | yes | found@10 +1 to +3 on CoREB (the cAST delta, adapted); top-1 not down — **measured 2026-11-28: NULL in Phase A and Phase B; probe has 0 headerable chunks. See below.** |
| **E2.2** | Markdown breadcrumb `doc > h1 > h2` into the same column. | strong (MRR@5 +11.7% on the answerable subset; 86.9% of top-1 results change) | yes | same bar as E2.1 |
| **E2.3** | Section path for `.toml`/`.yaml`/`.ini`. | weak (mechanism; nobody measured config) | yes | same bar, lower priority |
| **E2.4** | Merge adjacent small sibling nodes before cutting (fixes 31-line fragmentation). | strong (cAST: merge is half the algorithm) | yes | found@10 up at fewer chunks per file |
| **E2.5** | IDF/SIF weighting of token vectors in the static average. | weak (mechanism; nobody measured it for Model2Vec) | yes | found@10 up; this is also the cheap test of "is mean pooling the limiter" |
| **E2.6** | AST-node overlap instead of line overlap. | medium (cAST offers node overlap; our line overlap is unmeasured) | yes | found@10 up without a chunk-count blowup |

Do not run E2.1 and E2.2 in the same arm: they are different file types but the
same column, and one refactor bug would be attributed to the wrong one.

**E2.2 measured 2026-11-28, `quick` only, `EGR_CONTEXT=breadcrumb`. A structural
no-op on both banked corpora, so this run says nothing about headings and the
item stays open.**

| arm (legs=`static+fts`) | probe f@10 | probe top-1 | CoREB f@10 | CoREB top-1 |
|---|---|---|---|---|
| `off` | 46/49 | 36/49 | 112/120 | 66/120 |
| `breadcrumb` | 46/49 | 36/49 | 112/120 | 66/120 |
| `breadcrumb+path` | 46/49 | 36/49 | 113/120 | 65/120 |
| incumbent `path+title` | 46/49 | 36/49 | 115/120 | 67/120 |

Probe: all 11 sectioned files (8 `.md`, 2 `.yaml`, 1 `.conf`) are one chunk
starting at line 1, so no heading is ABOVE any chunk and the builder is the
identity — 50/50 envelopes byte-identical to `off`. CoREB is 900 code files
(`.cpp/.go/.py/.java/.rb`), 120/120 identical. `breadcrumb+path` therefore
measures the path line, not the breadcrumb: one answer enters the union (i0 →
rank 3) and one top-1 is lost (i88 1→2), which is worse than `path` alone
(114/114, 65/114, measured for E1.1).

The walker is pinned by `tests/test_breadcrumb.py` (ATX headings outside fenced
blocks, closing `#` stripped, setext ignored, toml dotted tables, yaml column-0
keys, ini sections, dedupe against the body's first line) and it does engage
when a heading is above a chunk: on a 4-chunk synthetic `guide.md` the static
cosines of the mid-file chunks move (0.2423/0.0080 → 0.2710/0.0321) and the
order changes, while chunk 1 is untouched because its heading is on its own
first line. What is missing is a corpus with multi-chunk sectioned documents.

**E2.5 measured 2026-11-28, `quick` only, `EGR_STATIC_IDF`: dead on CoREB, a
wash on probe.**

| arm | probe f@10 | probe top-1 | CoREB f@10 | CoREB top-1 |
|---|---|---|---|---|
| `off` | 46/49 | 36/49 | 112/120 | 66/120 |
| `idf` | 46/49 | 36/49 | 104/120 | 61/120 |
| `sif` | 47/50 | 36/50 | 106/120 | 62/120 |

CoREB is the kill, and the failure is the candidate union, not the rank: 8
answers (`idf`) and 6 (`sif`) that the plain mean held inside the static top
25/40 stop being candidates at all, so the denominator shrinks (112 → 104/106)
rather than the answers sliding down the list. On the queries both arms still
score, top-1 is 64→61 (`idf`, n=104) and 64→62 (`sif`, n=106); the union losses
include ranks 1, 1, 2 (`idf` i6/i58/i91). Probe is flat on the common 49; `sif`
adds one union entry (i19, absent → rank 5), the only recall it buys anywhere.

Mechanism: an abbreviated code query's informative tokens ARE the frequent ones
(`scores`, `array`, `sum`), so IDF downweights the tokens carrying the alignment
while upweighting identifiers that appear in a single chunk. The arm answers its
own question in the negative: reweighting the mean did not recover recall, it
removed candidates, so "common tokens dominate the mean" is not the limiter
these corpora expose.

`off` is byte-identical (`EGR_STATIC_IDF=off` vs unset, 50/50 probe envelopes).
The reweighted arms run the gather in-process (the daemon answers one pooled
vector), so the 16 MB artifact is read per query: probe mean_total_ms 325 → 385
(`idf`) / 423 (`sif`), CoREB 1450 → 1830 / 1776. A control
(`bench/stage1/local_gather_control.py`, 3 CoREB queries) shows the local gather
reproduces the daemon's static cosines exactly (max |Δ| 0.000e+00), so the
losses are the weighting and not the in-process path.

---

## Tier 3 — structural, multi-day, one at a time

| id | change | evidence | rebuild | gate |
|---|---|---|---|---|
| **E3.1** | Semantic merge: merge adjacent same-topic units at embed-cosine ≥ 0.85. | medium (2608.00824 stage 2; threshold empirical, single corpus) | yes — moves boundaries | found@10 up; **abort if the distractor stratum drops** |
| **E3.2** | Dual index (prefixed and de-prefixed) fused with RRF. | weak (listed as untested by the only paper; our own RRF lost once in the window saga) | 2× vectors | must beat the single prefixed index at equal cost, or it is dead |
| **E3.3** | Symbol-graph header: names of the functions this chunk calls. | weak | yes | found@10 up |
| **E3.4** | Per-candidate prefix arbitration (a cheap judge sees prefixed and plain, keeps the better). | weak (the paper's own recommendation, unverified) | no | up at ≤1.2× judge pairs |

---

## Tier 4 — model-level, parked

| id | change | why parked |
|---|---|---|
| **E4.1** | Own code-tuned static model (distil / train). | the static class has a ceiling; mean pooling is order-blind at any size. Only worth it after E2.5 tells us pooling is the limiter. |
| **E4.2** | LLM-written chunk summaries (doc2query-style). | $1 per million tokens, 8% of code rejected by the free endpoint's content filter, and its gain is ~1 point beside a dense embedder plus reranker. |
| **E4.3** | Bigger embedder (f2llm-160M). | 2× index time for a code row already 10 points ahead. Separate decision, not stage 1. |

---

## How an arm runs — no rebuild, no replica

Every item above is measured by driving **the product itself** (`./egr`, the
Python front end) with one knob flipped, not by writing a second pipeline beside
it. Three rules make that possible, and they are binding:

1. **Implementation language is Python.** An arm is an edit to `pyegr/` plus
   `pytest`; that is seconds. Rust is used only when a measured hot path cannot
   meet its budget in Python, and never for the experiment scaffolding.
2. **One knob per arm.** The knob is an env var while unproven and a documented
   flag only once it ships. A knob that changes embedded text must enter the
   digest, or the cache serves stale vectors and the arm measures nothing.
3. **The arm is scored by the same gate as the product.** `found@10` and `top-1`
   against committed expected paths and CoREB qrels. No LLM annotator — see
   Appendix C.3.

### Knobs this list needs

| knob | values | scope | digest |
|---|---|---|---|
| `EGR_CONTEXT` | `off`, `path`, `path+title` | static text and FTS5 text | yes |
| `EGR_HEADER` | `off`, `symbol`, `breadcrumb`, `both` | `header` column | yes |
| `EGR_HEADER_PARAMS` | `0`, `1` | symbol header | yes |
| `EGR_HEADER_IMPORTS` | `0`, `1` | symbol header | yes |
| `EGR_MERGE_SIBLINGS` | `0`, `1` | chunk boundaries | yes (boundaries move) |
| `EGR_JUDGE_PER_FILE` | `1`..`3` | judge candidate set | no |
| `EGR_QUERY_TITLE` | `0`, `1` | query build | no |
| `EGR_STATIC_IDF` | `0`, `1` | static pooling | yes |

The first six are text-shape knobs and therefore rebuild-gated. The last two
change no stored byte and can be flipped per call, which is why **E1.4** and
**E1.5** are the cheapest experiments on the list and are attempted first.

### The driver

One script, `bench/stage1/arm.py`, Python, no compile:

```
arm.py --arm NAME --corpus probe|coreb [--knob EGR_HEADER=symbol] --k 10
```

It runs the queries through `./egr quick --json` (and `./egr search` where the
index path is the subject), scores against the committed labels, and writes one
JSON per arm under `bench/stage1/results/`. Two arms are comparable only if the
script ran them in the same session, because the GPU embedder makes timing and
residency path-dependent.

Nothing in this list requires a Rust change. The one place Rust might earn its
way back is tree-sitter throughput on a large tree, and that is measured only
after E2.1 exists in Python and only if E0.3 shows the parse is the bottleneck.

---

## Two phases, and why the second one exists

**Phase A — shipped constraints.** Every item runs at the settings the product
uses today: union capped at 40, judge slice 110 words, per-file unlimited, the
2000-char chunk cap. Fast triage, and a fair comparison against the baseline.

**Phase B — idea-native settings.** Every idea is re-run with the constraint that
would otherwise hide it removed. An idea that fails in Phase A may simply be
measured through a keyhole: a text change cannot win a query whose answer sits
at rank 45 of a 40-slot union, and a chunk-content change cannot win when the
judge reads 110 words of it.

| idea family | constraint to release in Phase B | why |
|---|---|---|
| text shape (headers, breadcrumbs, path) | **union uncapped** (or 500) | the effect is pool membership; a cap hides it by construction |
| chunk content (slicing, merging, summaries) | **judge reads the whole chunk**, and `EGR_JUDGE_PER_FILE=0` | a 110-word window truncates the thing under test |
| ordering (cap, per-file, fusion) | judge present, k swept 5/10/20 | it is a ranking idea, not a recall idea |
| static scoring (IDF, pooling) | **judge absent**, full corpus, rank-based metric | isolates stage 1 from the judge's noise |
| boundary work (merge, snap) | **chunk cap raised** (4000) | the idea is about unit size; the cap pre-decides it |

Phase B reports the **rank** of the answer, not only `found@10`, because rank
moves continuously and a 6-place improvement that found@10 cannot see becomes
visible. At n=1,123 the resolution is +-1-2 queries; at n=120 it is +-4, which is
why Phase A results are triage and Phase B is the verdict.

A Phase A failure is not deleted: it is re-run in Phase B before the item is
called dead. Only items whose mechanism the code forbids (E1.4, one query per
judge batch) skip Phase B.

---

## Appendix A — dead, with the reason

| idea | killed by |
|---|---|
| Late chunking | needs mean-pooled vectors from an attention encoder. `f2llm` is last-token pooling; `potion` has no attention at all |
| Prefix as a separate vector, blended by weight | measured: λ=1.0 wins (0.5135 vs 0.3262 at 0.5). The prefix must be fully inside the embedded text |
| Query-side prefix toggling (keyword rule or classifier) | dead by construction — the effect is a query × document interaction |
| Two-tier document-first retrieval | doc-level mean vectors discard the chunk detail the prefix encodes |
| `MarkdownHeaderTextSplitter` as-is | defaults to `strip_headers=True`: headings move to metadata and leave the text, so nothing new is indexed |
| Doc2Query / docTTTTTquery | +15-30% on BM25 alone; ~1 point beside dense + reranker |
| LLM contextual retrieval | cost, plus the content-filter failure rate |
| Chunk-size sweep downward | measured flat; time up |

## Appendix B — evidence quality, so nobody over-quotes

| number | source | caveat |
|---|---|---|
| MRR@5 +23.8% | arXiv 2608.00824 | baseline is a blank-line + similarity-0.5 splitter; **+11.7%** on the answerable subset is the number that transfers |
| Recall@5 +4.3, Pass@1 +2.67 | cAST (EMNLP 2025) | measures **structure-aware chunking**, not headers. It supports E2.4, not E2.1 |
| CCH 4.72 → 6.04 (+27.9%) | NirDiamant notebook (KITE) | notebook benchmark, not peer-reviewed |
| FinanceBench 19% → 83% | same notebook | includes "segment extraction", a different trick; not transferable |
| header-aware +5-10% | Snowflake | finance corpus; and they found global doc context contributes most of it |
| distractor −16.7% | arXiv 2608.00824 | the only measured regression; check it on every arm |
| 86.9% top-1 churn | arXiv 2608.00824 | de-prefixing changes most answers — the effect is structural, not cosmetic |

## Appendix C — measurement rules learned the hard way

1. Re-measure the baseline in the same session as the arm; a banked number from
   before the GPU embedder flip is not a baseline.
2. One variable per arm. Two text changes in one commit cannot be attributed.
3. Answer-key gates only (CoREB qrels, probe expected paths). Never an LLM
   annotator: agreement collapses when the text under judgment is transformed
   (κ 0.45 → 0.04), which invalidates every absolute score.
4. Report the distractor stratum separately on every arm.
5. Reindex is 2.57× faster on the GPU than it was; that makes iteration cheaper,
   not free. Say which arm paid for a rebuild.
6. A null is a result. Write it down with the same care as a win.
