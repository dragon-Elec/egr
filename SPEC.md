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
3. Runs on **low-end hardware** (design target: 2-core CPU, 8GB DDR3).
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
├── index.db       SQLite: chunk metadata + FTS5 full-text index
└── vectors.bin    flat file:
                    [0..4)    magic "EGR1"
                    [4..8)    dim   u32 LE
                    [8..12)   count u32 LE
                    [12..28)  reserved 16 bytes (zero)
                    [28..)    per-dim f32 calibration scales (dim entries)
                    then      count rows × dim bytes (int8, symmetric)
```

- Vector quantization: symmetric int8 per dimension. Calibration scale
  per dim = max |value| observed at write time; stored in the header —
  they are meaningless separated from the file they calibrate. Dead
  dims (scale 0) are stored with scale 1.0.
- Row order == `chunks.rowid` ascending. v1 invariant; deletions force a
  full vector-file rebuild (accepted gap, §9).
- Writes are atomic: temp file + `rename(2)`.
- SQLite: `chunks` (metadata: path, line range, mtime, size, content
  hash) and `chunks_fts` (FTS5, tokenizer `porter unicode61`,
  **contentful** — body text is stored in the FTS table itself and
  nowhere else). Note: FTS5 with `content=''` (contentless) returns NULL
  from body selects — that mode is a known trap and is deliberately not
  used.

## 4. Chunking (v1: deliberately naive)

- Split text into lines. Any line longer than 2000 chars (minified
  files) is hard-split into ≤2000-char pseudo-lines on UTF-8 char
  boundaries so line accounting stays consistent.
- Accumulate ~60 lines per chunk; when closing a chunk, prefer to end
  on a closing-brace line (`}`, `});`, `…};`) if one occurs within 120
  lines of the target end.
- Whitespace-only input yields zero chunks.
- **No AST, no language detection.** This is the property that makes
  minified bundles work; do not "fix" it with tree-sitter.

## 5. Embedder contract

```rust
pub trait Embedder: Send + Sync {
    fn dim(&self) -> u32;
    fn model_id(&self) -> &str;   // persisted in DB meta; swap gate key
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}
```

- v1 ships `StubEmbedder`: blake3-hash-seeded deterministic unit
  vectors. Purpose: exercise the full pipeline (dim, batching,
  normalization, quantization, scan) with zero model dependencies. It
  is **not semantic** — in v1, retrieval quality is BM25-driven.
- v2 will ship a real model behind the same trait (no call-site
  changes):
  - Model: EmbeddingGemma-2, text component only, ONNX int8
    (group-wise quantized) export — 314 MB, third-party-measured
    0.9997 minimum cosine vs fp32 outputs.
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
- Registry rows are config data (model id, onnx path, dims, prefix
  templates). Adding a model must not require code changes.

## 6. Retrieval algorithm

1. Vector leg: mmap scan, cosine over dequantized rows → top 4k.
2. Lexical leg: FTS5 `bm25()` (lower = better, negate) → top 4k.
3. Fusion: reciprocal-rank fusion (RRF — score each item by
   Σ 1/(60 + rank), ranks only, raw scores ignored) → top k.
4. Output: rank, fused score, path, start line; `--show` prints first
   12 body lines.

## 7. CLI surface (agent-safe by design)

```
egr index <path> [--force]     incremental: skip files whose (path,size,mtime,blake3) match
egr search <query> [-k N] [--path P] [--show]
egr status
egr drop <path> | --all
```

- k clamps to 1..=100 with a warning.
- Hard limits: 32 MB per file; files containing NUL in the first 8KB
  are treated binary and skipped.
- Walk excludes the index's own directory, `.git`, `target`.
- Index root defaults to cwd; state lives under `<root>/egr/`.

## 8. Sizing (why this is enough)

- 256-dim int8 = 256 B/vector: 1M chunks = 256 MB — fits the page cache
  on both target machines (8 GB desktop; 8 GB DDR3 laptop).
- Scan cost at 1M × 256d ≈ 10ms scalar; SIMD later if measured need.

## 9. Known gaps (milestone 1, pre-declared)

1. Vector file is fully rebuilt on every `index` run (re-embeds all DB
   chunk bodies). Milestone 2: cache embeddings by chunk hash; append
   with hole reuse.
2. No .gitignore parsing (hardcoded 3-dir exclusion only).
3. `search --path` is SQL `LIKE '%…%'` — substring, not glob.
4. `resolve()` runs one query per result id (N ≤ 100; acceptable).
5. No watch mode (staleness handled by per-run incremental diff).
6. No MCP server yet (planned: stdio MCP with the same verb surface).
7. FTS5 query errors on queries containing unescaped syntax (e.g. a
   query that is only `"`) are not wrapped into friendly output.

## 10. Probe harness (gates milestone 2)

Build a reproducible corpus: a directory containing (a) a large
minified single-line JS file, (b) normal multi-file source, (c) prose.
Ground truth: a fixed list of ~40 natural-language queries, each with
the file (+ line range when unambiguous) that must be found.

PASS bar: real model must beat the stub (effectively BM25-only) by
≥15 recall@10 points on the semantic half of the query set (queries
whose answer contains none of the query's tokens). Lexical half must
not regress.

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
3. Storage: does the vector file written by `store::write_vectors`
   match the §3 byte layout exactly (offsets, LE, scales)?
4. Is row order == rowid order actually guaranteed on every path
   (rebuild after deletion, drop --all, force)?
5. Chunker: do the §4 invariants hold on adversarial input (empty
   file, only whitespace, 500k-char line, CRLF, no trailing newline)?
6. CLI: does an unknown flag hard-error? Does k=0 / k=100000 behave
   per §7?
7. Anything in the code that contradicts this spec is a finding;
   anything in this spec the code ignores is a finding.
