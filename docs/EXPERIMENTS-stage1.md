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

---

## Tier 2 — one day each, tree-sitter

Dependency: `tree-sitter` + `tree-sitter-language-pack` (prebuilt wheels). No AST
engine of our own. Take the formatter logic from `Nugine/astchunk`
(`ContextualFormatter`) and `yilinjz/astchunk` (`chunk_expansion`); do **not**
take their chunker — our boundaries are inside the digest.

| id | change | evidence | rebuild | gate |
|---|---|---|---|---|
| **E2.1** | Scope chain per code chunk: walk `node.parent` to scope nodes, include **parameters**, include **imports** for methods, dedupe when the chunk already starts at the declaration. | strong for the mechanism (cAST/astchunk, code-chunk); the header alone is unmeasured in any paper | yes | found@10 +1 to +3 on CoREB (the cAST delta, adapted); top-1 not down |
| **E2.2** | Markdown breadcrumb `doc > h1 > h2` into the same column. | strong (MRR@5 +11.7% on the answerable subset; 86.9% of top-1 results change) | yes | same bar as E2.1 |
| **E2.3** | Section path for `.toml`/`.yaml`/`.ini`. | weak (mechanism; nobody measured config) | yes | same bar, lower priority |
| **E2.4** | Merge adjacent small sibling nodes before cutting (fixes 31-line fragmentation). | strong (cAST: merge is half the algorithm) | yes | found@10 up at fewer chunks per file |
| **E2.5** | IDF/SIF weighting of token vectors in the static average. | weak (mechanism; nobody measured it for Model2Vec) | yes | found@10 up; this is also the cheap test of "is mean pooling the limiter" |
| **E2.6** | AST-node overlap instead of line overlap. | medium (cAST offers node overlap; our line overlap is unmeasured) | yes | found@10 up without a chunk-count blowup |

Do not run E2.1 and E2.2 in the same arm: they are different file types but the
same column, and one refactor bug would be attributed to the wrong one.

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
