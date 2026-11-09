# egr — embedding grep · SPEC v0.1

Status: milestone 1 shipped (CLI skeleton, stub embedder). Milestone 2 (real
model) in design. This document is the contract of record — the reviewer
agent audits the implementation against it.

---

## 1. Purpose

`egr` is a **semantic grep for anything text-shaped**: hybrid BM25+vector
search over code, prose, logs, docs — including minified bundles where
tree-sitter-based tools (AFT, IDE indexing) produce garbage.

**Positioning:** complements AFT; does not compete.
- AFT wins: structured code in project roots, call graphs, LSP integration.
- egr wins: minified/generated text, non-code text, arbitrary external paths
  (`/tmp`, extracted asars), low-end hardware (2-core DDR3 target).

## 2. Non-negotiable design constraints

1. **No daemon.** CLI in, results out, exit. State lives on disk.
2. **No unbounded RAM.** Vectors live in a mmap'd flat file; the kernel
   page cache is the only in-memory copy and evicts under pressure.
   (AFT on this same 8GB box reached ~11GB RSS by holding parse trees +
   fp32 vectors + chunk text resident forever; egr must never do this.)
3. **Exact scan, no ANN.** Below ~10M vectors, brute-force mmap scan
   (<10ms) beats approximate indexes. If scale ever exceeds that, add ANN
   without changing the file format.
4. **Model swap = hard gate.** Vector file + DB record their model_id and
   dim; a mismatch refuses with instructions, never silently mixes.
5. **Every state-changing command prints telemetry** (files, chunks,
   skipped, elapsed, model). No silent successes.
6. **Unknown flags error loudly.** Ranges clamp with a visible warning.

## 3. Storage layout

```
<root>/egr/
├── index.db       SQLite: chunks metadata + FTS5 (porter, contentful)
└── vectors.bin    flat: EGR1 | dim u32 | count u32 | reserved 16 |
                          per-dim f32 scales | count x dim u8 rows
```

- Vectors: int8 symmetric per-dim calibration (scale = max|v| per dim).
  Dequantized only inside the scan loop.
- Row order == chunks.rowid order (v1 invariant; deletions require
  full vector rebuild until milestone 2 ships append+holes).
- Chunk text lives only in FTS5. Resolve-to-text happens after top-k.
- Write path: temp file + rename (atomic).

## 4. Chunking (v1, deliberately naive)

- Split lines; a "line" longer than 2000 chars (minified) is hard-split
  into 2000-char pseudo-lines on UTF-8 boundaries.
- Accumulate ~60 lines per chunk, snap to closing-brace lines when one
  occurs within 120 lines. Empty input yields zero chunks.
- NO AST. This is the anti-AFT property — must keep working on a
  500k-char single-line JS bundle.

## 5. Embedder contract

```rust
pub trait Embedder: Send + Sync {
    fn dim(&self) -> u32;
    fn model_id(&self) -> &str;
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}
```

- v1 ships `StubEmbedder`: blake3-hash-seeded unit vectors. Deterministic,
  plumbing-accurate, NOT semantic (BM25 carries relevance in v1).
- v2 ships `GemmaEmbedder` behind the same trait (no call-site changes):
  - Model: `onnx-community/embeddinggemma-2-ONNX` text component, q8
    (314MB, measured 0.9997 cosine vs fp32).
  - Runtime: `ort` crate (ONNX Runtime, in-process, VNNI autodetect).
    Rejected: fastembed (model-zoo lag; provenance: openhuman removed it),
    burn-onnx (compile-time baking, no quant kernels), candle (no support),
    GGUF/llama.cpp (runtime + daemon-adjacent, no measured advantage).
  - Output dims: 256 (MRL truncation, 76.18 code score vs 78.68 @768d;
    renormalize after truncation — mandatory).
  - Prefixes (mandatory):
    - query: `task: code retrieval | query: {q}`
    - document: `title: {filename} | text: {chunk}`
  - Precision: fp32 activations; never fp16 (NaN per model card).
- Registry (config-driven, one row per model):
  | profile  | model            | dims | target        |
  |----------|------------------|------|---------------|
  | quality  | gemma-2 q8       | 256  | desktop       |
  | tiny     | F2LLM-v2-80M     | 320  | 2-core laptop |
  `auto` profile hardware-detects (VNNI + RAM >= 8GB => quality).

## 6. Retrieval

1. Vector leg: mmap scan, cosine over dequantized rows, top 4k.
2. Lexical leg: FTS5 bm25(), negated, top 4k.
3. Fusion: reciprocal-rank fusion (k=60), take k.
4. Results: rank, fused score, path, line range; `--show` prints body head.

## 7. CLI surface (agent-safe)

```
egr index <path> [--force]     incremental by (path,size,mtime,blake3)
egr search <query> [-k N] [--path P] [--show]
egr status
egr drop <path> | --all
```

- Agent-exposed knobs are words not numbers: query, k (clamped 1..=100),
  path filter. Model/backend/dims live in config file (owner-only).
- 32MB per-file cap. Binary sniff (NUL in first 8K) skips non-text.
- Index excludes `egr/`, `.git/`, `target/` (real .gitignore parsing:
  outstanding, milestone 2).

## 8. Verified evidence (2026-11-09)

- Cardinality ceiling: 1M chunks @ 256d int8 = 256MB vectors — fits page
  cache on both target machines.
- gemma-2 q8 fidelity: 0.9997 min cosine vs fp32 (text; measured by
  onnx-community card; independently consistent with MLX affine-8 0.99981).
- Ranking-level effect of quantization remains UNMEASURED — gated by the
  probe harness before gemma becomes default (see §10).

## 9. Known gaps (milestone 1, accepted)

- Vector rebuild is full-rebuild per index run (re-embeds DB content).
  Milestone 2: hash-cache chunk embeddings; append-only vector file with
  hole reuse.
- No .gitignore parsing. No watch mode (mtime-diff per invocation instead).
- `search --path` uses SQL LIKE — substring, not gitignore-glob.
- resolve() does per-id queries (N small, acceptable; batch IN later).
- No MCP server yet (planned: stdio MCP exposing index/search/status/drop
  with the same schema as CLI).

## 10. Probe harness (gates milestone 2)

Corpus: extracted DeepAI asar (~200 files, ~2k chunks, minified JS) with
known ground-truth targets (`startDeepAISignIn`, `exchangeDeepAICode`,
`machine-id detect`, happy-eyeballs timeout fix site, local transport
proxy). 40 NL queries, measure recall@10 per model:
- stub (baseline floor — BM25-only effective)
- gemma-2 q8 @256d
- F2LLM-v2-80M (if ONNX exportable without bespoke tooling)

PASS = gemma q8 recall@10 >= stub + 15 points. FAIL = investigate prefix
handling first, quant second, model third. No model ships as default
without passing.

## 11. Rejected-alternatives ledger

- Vector DB / sqlite-vec: BLOB decode per row vs flat-file zero-copy.
- HNSW/ANN: wrong side of the scale math at our corpus sizes.
- SpacetimeDB: server; violates no-daemon.
- Contentless FTS5: returns NULL body on select — bitten once already.
- fastembed-rs: curation gate on every model + upstream bitrot evidence.
- burn-onnx: compile-time baked models break the registry design.
- gemma-2 GGUF/unsloth: no measured embedding fidelity, wrong runtime.
