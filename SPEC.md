# egr — embedding grep · SPEC v0.1

Status: milestone 1 shipped (CLI skeleton, deterministic stub embedder).
Milestone 2 (real embedding model) in design. This document is the
contract of record — audit the implementation against it.

---

## 1. Purpose

`egr` is a command-line **semantic search over arbitrary text on disk**:
code, prose, logs, docs, minified bundles. It combines classical keyword
scoring (BM25) with vector similarity (embedding models) and fuses the
two ranked lists.

Distinguishing properties vs existing code-search tools:
1. Works on **minified/generated text** (e.g. a 500,000-character
   single-line JavaScript bundle) — no syntax-tree parsing anywhere.
2. Works on **any path** (`/tmp`, extracted archives), not only project
   roots.
3. Runs on **low-end hardware** (design target: 2-core CPU, 8GB DDR3 —
   a 5th-gen Intel Core i3). **CPU floor: AVX2** — the prebuilt static
   ONNX Runtime linked by `ort` (pyke 1.31) requires it and SIGILLs
   below. The DDR3-era target has it (5th-gen = Broadwell; AVX2 arrived
   gen 4). Pre-Haswell CPUs are out of scope; supporting them would need
   a custom no-AVX2 ORT build, a conscious decision this spec does not
   make.
4. **No background process** — a short-lived CLI binary; all state on
   disk.

## 2. Non-negotiable design constraints

Each constraint has an in-document reason; challenge the reason with
evidence, not preference.

1. **No daemon.** Every command is: start, do work, print telemetry,
   exit. Reason: predictable resource behavior; a long-lived process with
   caches is how comparable tools balloon to multi-GB RSS on 8GB
   machines (observed in the wild with indexed-code tools that keep
   parse trees and fp32 vectors resident for the project lifetime).
2. **Bounded RAM via mmap.** Vector data lives in a memory-mapped flat
   file (mmap: the OS lazily pages a disk file into memory; it evicts
   pages under memory pressure without application cooperation). The
   kernel page cache is the only in-memory copy of vectors. Chunk text
   is read from SQLite only for the final top-k results.
3. **Exact brute-force scan, no ANN** (approximate nearest-neighbor
   index: a graph/tree structure trading exactness for speed at 10M+
   vectors). At ≤1M chunks, a linear scan over a page-cached mmap is
   <10ms; ANN adds RAM-resident graph structures and code for no
   latency win. Format must not preclude adding ANN later.
4. **Model swap is a hard gate.** Index refuses to mix vectors from
   different models/dims; the error must tell the user how to rebuild.
5. **Every state-changing command prints telemetry**: files seen,
   skipped-unchanged, new chunks, total, elapsed, model id. No silent
   successes.
6. **Unknown flag = hard error.** Out-of-range known flags clamp with a
   visible warning (agent ergonomics: complete-with-clamp beats
   error-retry loops).

## 3. Storage layout

```
<root>/egr/
├── index.db       SQLite: chunk metadata + FTS5 full-text index + files table
└── vectors.bin    flat file (EGR2):
                    [0..4)    magic "EGR2"
                    [4..8)    dim   u32 LE
                    [8..12)   count u32 LE
                    [12..28)  reserved 16 bytes (zero)
                    [28..)    per-dim f32 calibration scales (dim entries)
                    then      count × i64 LE rowid map (explicit row → chunks.rowid)
                    then      count rows × dim bytes (int8, symmetric)
```

- The rowid map lives **inside** vectors.bin: DB and vectors are one
  atomic artifact and cannot drift as two files could. Rows need not be
  dense (`drop` removes rows by rewriting surviving bytes; rowids keep
  gaps).
- Vector quantization: symmetric int8 per dimension, two's complement
  (encode `round((v/scale).clamp(-1,1)*127) as i8`; decode
  `byte as i8 / 127 * scale`). Calibration scale per dim = max |value|
  observed at write time; stored in the header — meaningless separated
  from the file they calibrate. Dead dims (scale 0) stored as 1.0.
- Storage-quant error budget is separate from model-quant fidelity:
  int8-per-dim cosine error ≤ ~1/127 per dim by construction; do not
  quote the ONNX model's 0.9997 (that is the *model weights'*
  quantization) as a storage-fidelity figure.
- Writes are atomic: temp file + `rename(2)`. Structural validation at
  open (`validate()`): magic, sane dim, exact file-size match — a
  truncated/corrupt file errors with a rebuild instruction, never a
  panic.
- SQLite: `chunks` (path, line range, mtime, size, chunk hash),
  `chunks_fts` (FTS5, `porter unicode61`, **contentful** — body text
  lives in the FTS table and nowhere else; `content=''` is a known
  NULL-body trap, deliberately not used), and `files`
  (`path PRIMARY KEY, size, mtime, hash`) — the per-file content-hash
  row powering the incremental skip.
- Rebuild strategies (both preserve EGR2 semantics byte-identically):
  - `index`: **streaming two-pass rebuild** — pages of ≤64 chunks
    (`VecBatch::MAX`, the constant that bounds RSS; do not "simplify"
    it back to load-everything), pass 1 accumulates per-dim max-abs,
    pass 2 quantizes + writes. Never holds corpus-sized state.
  - `drop`: **row-copy rewrite** — surviving rows copied through the
    rowid map, no model call. O(n·dim) file I/O, independent of model.

## 4. Chunking (v1: deliberately naive)

- Split text into lines. Any line longer than 2000 **chars** (not
  bytes — CJK/emoji minified lines) is hard-split into ≤2000-char
  pseudo-lines on UTF-8 char boundaries so line accounting stays
  consistent.
- Accumulate ~60 lines per chunk; when closing a chunk, prefer to end
  on a closing-brace line (`}`, `});`, `…};`) if one occurs within 120
  lines of the target end.
- Whitespace-only spans never produce chunks.
- **Piece size is capped at 2000 chars; whole-chunk size is bounded
  only by `MAX_PIECE_CHARS × CHUNK_MAX_LINES` (~242k chars) and is not
  independently capped.** Milestone 2 adds a whole-chunk cap for the
  model's token budget.
- **No AST, no language detection.** This is the property that makes
  minified bundles work; do not "fix" it with tree-sitter.

## 5. Embedder contract

```rust
pub trait Embedder: Send + Sync {
    fn dim(&self) -> u32;
    fn model_id(&self) -> &str;   // persisted in DB meta; swap gate key
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    // Ceremony lives in the backend, not the call sites: the streaming
    // rebuild calls chunk_input in BOTH passes so rebuilds are
    // byte-identical, and search calls query_input before embedding.
    fn chunk_input(&self, path: &str, body: &str) -> String;
    fn query_input(&self, query: &str) -> String;
}
```

- v1 ships `StubEmbedder`: blake3-hash-seeded deterministic unit
  vectors. Purpose: exercise the full pipeline (dim, batching,
  normalization, quantization, scan) with zero model dependencies. It
  is **not semantic** — with the stub, retrieval quality is BM25-driven.
- v2 (shipped, commit `b803459`) puts a real model behind the same
  trait:
  - Model: EmbeddingGemma-2, ONNX int8 (group-wise quantized) export from
    `onnx-community/embeddinggemma-2-ONNX` — 314 MB, third-party-measured
    0.9997 minimum cosine vs fp32 outputs (locally probed: 0.999911
    worst-case on our corpus, 7/7 ranking agreement). **The export is
    the full multimodal graph**: audio/vision towers are present in the
    artifact, never executed, and fed zero-length `[0, 512]` tensors
    (verified live: `sentence_embedding` `[1, 768]`, L2 norm exactly
    1.000000). There is no text-only export for this model. Accepted
    cost, stated plainly: ~90–100 MB of the 314 MB artifact is tower
    weights egr never runs, and all 314 MB must be resident because ORT
    loads one session for the whole graph. The three multimodal inputs
    are MANDATORY graph inputs; omitting them fails the run.
  - **The graph pools for us**: it exposes a `sentence_embedding`
    output (masked mean-pooled + L2-normalized, 768-dim). Do NOT
    re-pool `last_hidden_state` manually — the graph's own pooling is
    definitionally correct for gemma's training recipe, and manual
    pooling here would be a duplicate (and divergent) code path.
  - Runtime: ONNX Runtime via the `ort` crate, in-process. Rejected
    with reasons (audit these, don't re-litigate without new evidence):
    `fastembed` (curated model-zoo lag), `burn-onnx` (models baked at
    compile time; no int8 kernels), `candle` (arch unsupported),
    llama.cpp/GGUF (extra runtime, no measured fidelity for this
    model class).
  - Output: 256 of 768 dims via Matryoshka truncation (MRL: the model
    is trained so leading-dim prefixes stay usable; **re-normalize
    after truncation — mandatory**, unnormalized truncation silently
    degrades ranking).
  - Mandatory task prefixes (model is trained with them):
    - queries:  `task: code retrieval | query: {text}`
    - documents: `title: {filename} | text: {chunk}`
  - Precision: fp32 activations; **never fp16** (NaNs; documented by
    the model card).
  - Tokenizer: the model's `tokenizer.json` via the `tokenizers` crate
    (same crate/version and load pattern as the AFT reference).
    **Truncation is ours to set**: gemma's config ships an unbounded
    `model_max_length`, so the loader forces `max_length = 2048`. A
    whole-chunk cap (gap §9.8) keeps real chunks far below that; the
    truncation is a safety net, and silently truncated chunks are a
    known telemetry gap.
- Registry rows are config data (model id, onnx path, dims, prefix
  templates). Adding a model must not require code changes.
- **model_id must incorporate the artifact identity** —
  `gemma-2-q8:<weights-hash>:<tokenizer-hash>` (blake3 prefixes,
  computed in the same single read that verifies integrity). Weights
  alone are insufficient: the same weights with a different tokenizer
  produce different vectors for the same text. Same protection class
  as EGR2's in-file rowid map, applied to model identity. The swap
  gate keys on this string; a hand-written label is not sufficient.
- Artifact integrity: `models/<name>/SHA256SUMS` pins every load-bearing
  file and the loader verifies it (sha256, one read per file, no
  subprocess) before the first session, refusing mismatches — a 313 MB
  third-party download is not auditable by size alone.
  `SHA256SUMS.reference` lists optional artifacts (the fp32
  ground-truth pair) and is **never verified on startup**: those files
  are not read by egr, and requiring 1.08 GB of dead weight would make
  the documented q8-only download list fail to start.

## 6. Retrieval algorithm

1. Vector leg: mmap scan, cosine over dequantized rows → top 4k
   candidates (4 × the requested k, not a fixed 4000 — the multiplier
   scales with the request). Scoped (`--path`) variant checks row
   membership **before** the dot product (no scoring/allocation for
   out-of-scope rows) but traversal is still O(n) rowid lookups; a
   sorted-rowid jump index is deferred to milestone 2.
2. Lexical leg: FTS5 `bm25()` (lower = better, negate) → top 4k
   candidates (same 4×k rule); `--path` scope is a WHERE-clause
   predicate, applied inside both legs (never after candidate fetch —
   a post-filter starves fusion when out-of-scope matches crowd out
   in-scope ones). Scope matching: `path = ?1 OR path LIKE
   escaped(?1)||'/%' ESCAPE '~'` — separator-aware (never `x` matching
   `xyz`), wildcards escaped (never `a_b` matching `axb`).
3. Fusion: reciprocal-rank fusion (RRF — score each item by
   Σ 1/(60 + rank), ranks only, raw scores ignored) → top k.
4. Output: rank, fused score, path, start line; `--show` prints first
   12 body lines.

## 7. CLI surface (agent-safe by design)

```
egr index <path> [--force]     incremental: skip files whose (path,size,mtime,blake3)
                                all match the files table — content-hash wins over
                                (size,mtime): a same-size edit with a restored mtime
                                re-indexes. An mtime-only change re-chunks (the
                                tuple is a conjunction); correct, mildly wasteful.
egr search <query> [--k N] [--path P] [--show]
egr status
egr drop <path> | --all
```

- k clamps to 1..=100 with a warning.
- Hard limits: 32 MB per file; files containing NUL in the first 8KB
  are treated binary and skipped.
- Walk excludes: the index dir `<root>/egr` (exact prefix), `.git`
  (component), and `target/` **only at the walk root** (a nested
  `target/` is user content and is indexed). The `--root` flag is
  canonicalized once at startup; every path comparison (walk
  exclusion, `--path` scope, `drop` candidates) operates on absolute
  paths — relative-vs-absolute form mismatch was a three-round bug
  class, now killed at the boundary.
- `--path` resolves against `--root` (not process CWD); a vanished
  `--path` warns and returns `no results` (exit 0), never errors.
- `drop` resolves its argument against stored index paths
  (canonicalize → root-joined → raw), so it works on files already
  deleted from disk; a path that was never indexed errors loudly.
- Index root defaults to cwd; state lives under `<root>/egr/` and is
  derived state — never committed to version control.

## 8. Sizing (why this is enough)

- 256-dim int8 = 256 B/vector: 1M chunks = 256 MB — fits the page cache
  on both target machines (8 GB desktop; 8 GB DDR3 laptop).
- Scan cost at 1M × 256d ≈ 10ms scalar; SIMD later if measured need.

## 9. Known gaps (milestone 1, pre-declared)

1. Vector rebuild on `index` is streaming but still full-rebuild
   semantics (all chunks re-embedded, two passes). Milestone 2: cache
   embeddings by chunk hash; append with hole reuse; single-pass.
2. No .gitignore parsing (index-dir/.git/root-target exclusions only).
3. Scoped vector traversal is O(n) in rowid lookups (arithmetic
   skipped, §6.1); sorted-rowid jump index deferred.
4. `resolve()` runs one query per result id (N ≤ 100; acceptable).
5. No watch mode (staleness handled by per-run incremental diff).
6. No MCP server yet (planned: stdio MCP with the same verb surface).
7. FTS5 query surface (fixed in r8): raw queries are now split into
   alphanumeric tokens, quoted, and ANDed (`html.parser` →
   `"html" "parser"`), so punctuation can no longer reach FTS5 as
   syntax and keywords like `AND` cannot leak. Remaining limits:
   no phrase search, no boolean operators, no column filters — every
   query is an AND of quoted terms. A query with no word characters
   skips the lexical leg entirely (vector leg still answers).
8. Whole-chunk size not independently capped (§4); the tokenizer's
   forced truncation (2048 tokens) bounds inference cost but drops an
   oversized chunk's tail **silently** — a truncated-chunk telemetry
   count is owed with the cap (r8).
9. EGR2 `open` validates structure but not rowid semantics (ascending,
   unique, > 0) — the map is the last line of defense against DB/vector
   drift and should assert them (r5 S9, accepted, unscheduled).
10. `drop --all` and history: committed index artifacts in early git
    history (absolute /tmp paths) must be scrubbed with git filter-repo
    before any public release.

## 10. Probe harness (the milestone-2 model gate)

Run it: `probe/run.sh` (release binary; ~80 s for both backends).
Corpus is committed and self-contained (`probe/corpus/`, 39 files): a
single-line 12 KB minified bundle, source files, ops configs and
scripts, prose docs, CSV/TSV/log data. Ground truth is
`probe/queries.tsv`: 40 queries, 20 semantic and 20 lexical, each with
the file that must appear in the top 10 (a row may accept several
equally-correct answers, joined by `|`).

The script enforces ground-truth honesty before measuring: every
semantic query must share **no qualifying token** (≥3 chars, common
stopwords excluded) with its answer file, checked case-insensitively
against the indexed text; every lexical query must literally contain
all of its tokens. A violation aborts the run — the semantic half
cannot silently become a lexical test.

PASS bar: gemma must beat the stub (hash vectors + BM25, effectively
lexical) by ≥15 recall@10 points on the semantic half; lexical half
must not regress.

**Measured 2026-11-09, release binary, k=10:**

| backend | semantic recall@10 | lexical recall@10 |
|---|---|---|
| stub | 8/20 (40.0%) | 20/20 (100%) |
| gemma-2-q8 | 17/20 (85.0%) | 20/20 (100%) |

Delta: **+45 points** ({bar 15}). Lexical: +0.0. PASS.

Honest caveats: (a) the corpus is ~45 chunks, so top-10 contains
~22% of the corpus by chance — the gate is the *delta*, not absolute
recall; (b) three gemma semantic misses remain, all real model limits
rather than harness artefacts: "after uploading, how do we know the
change took effect" (deploy.sh), "what keeps ailing pods from being
sent traffic until they answer" (k8s.yaml), "preventing a burst of
keystrokes from spamming the other machine" (bundle.min.js); (c) one
semantic row accepts two answers because `lib/retry.rs` implements the
same behaviour as the bundled helper and is the better hit.

## 11. Rejected-alternatives ledger

- Vector DB / sqlite-vec extension: per-row BLOB decode vs flat-file
  zero-copy; a DB buys nothing at our scale and dims our hot path.
- ANN indexes (HNSW etc.): wrong side of the scale math (§8).
- In-memory vector storage: multi-GB RSS failure mode of comparable
  tools; mmap has identical warm latency with eviction semantics.
- Contentless FTS5 (`content=''`): NULL body selects — trap, avoided.
- fastembed crate: every new model waits on upstream curation; plus
  observed maintenance risk in its user base.
- burn-onnx: compile-time model baking breaks the config-driven
  registry.
- GGUF quant ecosystem: no published embedding-fidelity measurements
  for the chosen model class; extra runtime dependency.

## 12. Audit checklist (for the reviewer)

1. Does every code path honor §2 constraints? (e.g. is the 32 MB cap
   checked before reading? does `drop --all` clean WAL sidecars?
   does `--force` handle a half-deleted index dir?)
2. Are §9 gaps accurately stated — any gap *not* listed?
3. Storage: does the vector file written by `rebuild_vectors_streaming`
   (index path) and `rebuild_vectors_from_db` (drop path) match the §3
   byte layout exactly (offsets, LE, scales)? Note: `store::write_vectors`
   no longer writes the index — it survives only for the empty-file case
   (`drop --all`).
4. EGR2 rowid map: does every row have a map entry, and are rowids
   unique and > 0 across every write path? (There is deliberately **no**
   row-order invariant — the map exists precisely so deletions can leave
   gaps; do not "fix" the code to restore density. This is also §9.9's
   open validation gap: `open` does not yet assert uniqueness/>0.)
5. Chunker: do the §4 invariants hold on adversarial input (empty
   file, only whitespace, 500k-char line, CJK long lines, no trailing
   newline)?
6. CLI: does an unknown flag hard-error? Does k=0 / k=100000 behave
   per §7?
7. Anything in the code that contradicts this spec is a finding;
   anything in this spec the code ignores is a finding.
