# egr — embedding grep · SPEC v0.9

Status: **shipped through v0.9.2** — CLI surface complete (index/search/status/
drop/quick/serve), two real embedding backends plus potion (quick's static gate),
MCP server shipped, agent-facing error contract. `egr --version` prints
`egr 0.9.2` (the package version; `pyproject.toml` agrees). This document is the
contract of record: audit the implementation against it, and treat any place
the code and this document disagree as a finding (§12.7).

---

## 1. Purpose

`egr` is a command-line **semantic search over arbitrary text on disk**:
code, prose, logs, docs, minified bundles. It combines classical keyword
scoring (BM25) with vector similarity (embedding models) and fuses the two
ranked lists.

Distinguishing properties vs existing code-search tools:
1. Works on **minified/generated text** (e.g. a 500,000-character single-line
   JavaScript bundle) — no syntax-tree parsing anywhere.
2. Works on **any path** (`/tmp`, extracted archives), not only project roots.
3. Runs on **low-end hardware** (design target: 2-core CPU, 8 GB DDR3 — a
   5th-gen Intel Core i3). **CPU floor: AVX2** — the prebuilt static ONNX
   Runtime linked by `ort` (pyke 1.31) requires it and SIGILLs below. The
   DDR3-era target has it (5th-gen = Broadwell; AVX2 arrived gen 4).
   Pre-Haswell CPUs are out of scope; supporting them needs a custom no-AVX2
   ORT build, a conscious decision this spec does not make.
4. **Exactly one background process, and only for models.** `egr serve` exists
   because a cold model load costs more than the query it precedes (§2.1); every
   other command is a short-lived CLI and all state lives on disk. Nothing else
   stays resident, and a read never depends on the daemon to be correct.
5. **Machine contract, not just a human CLI** — every failure is a structured
   JSON error on stdout with an actionable `hint` (§7.4). Agents are a
   first-class caller, not an afterthought.

## 2. Non-negotiable design constraints

Each constraint has an in-document reason; challenge the reason with evidence,
not preference.

1. **One daemon owns the models and schedules queries.** `egr serve` is the
   single long-lived process. Its entire responsibility is (a) hold the model
   sessions it has been asked for — one per `(model_id, runtime)` resident, not
   one per process — (b) **schedule** the work arriving
   on its socket — order, concurrency, batching are its decisions, not the
   caller's — and (c) keep resident memory bounded and shared. It knows nothing
   about paths, chunking, fusion weights, or ranking; all of that stays in the
   client, so a daemon can never produce a wrong answer, only a clean refusal
   when `model_id` or protocol version disagrees.

   **One daemon per socket path.** Enforcement is the unix socket `bind()`
   itself: it is atomic, so the second `serve` on the same path fails
   `EADDRINUSE` and exits. No lock file, no PID probe. A second model is a
   **resident**, not a second daemon: residents are keyed `(model_id, runtime)`
   and loaded lazily, so an ort embedder and a burn judge coexist behind one
   socket without either being able to write into the other's index (a
   mismatched attach is refused by name). A second daemon requires an explicit
   `--socket`.

   **The stale-socket edge (2026-11-15):** `EADDRINUSE` is only half the
   mutex. A refused connect on an existing node used to be read as "the
   daemon died" and the node unlinked — but refused is also the answer in a
   *starting* daemon's bind→listen window, so under load a second serve could
   unlink a first serve's fresh node and rebind, leaving two listeners on the
   same path string (distinct inodes; observed once: ~180 MB + ~695 MB
   orphaned pair, plus a "removed stale socket" line in serve.log). The
   cleanup path therefore requires **age + refusal** before any stale verdict
   (a refused node younger than the grace window is presumed starting, never
   unlinked), and the daemon self-checks that the path still names its inode
   while it runs — a daemon that loses its node logs loudly and self-exits
   instead of squatting. The same rule applies to `serve --stop`.

   **Scheduling policy (measured, 6 cores, f2llm-80m):** one session, one serial
   queue, all cores per call. Concurrency is an anti-optimization at this model
   size — 2 threads measured **0.76×** throughput (303 ms/query vs 231 ms) and
   +131 MB RSS; 4 threads **0.75×** and +267 MB. Each call already saturates the
   cores through intra-op threading, and each concurrent call allocates its own
   activation arena. Batching independent requests into one inference call also
   loses (**0.58×**, 28.9 ms/query vs 16.7 ms) to padding waste. The daemon must
   not adopt a thread pool or a batcher without new measurements contradicting
   this.

   **Fallback:** client auto-spawns a daemon; if spawn or connect fails it runs
   in-process exactly as before. `--no-daemon` forces that path. The daemon may
   never make the tool less reliable than in-process execution.

   Reason for the reversal (previously: "no daemon, start-work-exit"): a cold
   invocation pays **578 ms** of model load (session 329 + tokenizer 248), which
   is **98.8%** of a small-corpus search, while a warm call is **6.7 ms** — a
   **60×** difference. The prior constraint's stated fear was unbounded RSS, and
   that fear is answered by the opposite property: a daemon makes RSS
   **constant** rather than multiplicative. Ten parallel in-process searches cost
   10 × ~250 MB; one daemon holding one session costs ~290 MB regardless of
   caller count. Bounded-and-shared beats small-and-repeated. Every individual
   process must still keep its own allocation honest: mmap (§2.2) remains the
   only in-memory copy of vectors, and the daemon must not accumulate per-request
   state — no growing result caches, no corpus in RAM, no per-path memo tables.
2. **Bounded RAM via mmap.** Vector data lives in a memory-mapped flat file
   (mmap: the OS lazily pages a disk file into memory; it evicts pages under
   memory pressure without application cooperation). The kernel page cache is
   the only in-memory copy of vectors. Chunk text is read from SQLite only for
   the final top-k results. Measured on this design: 703 MB peak RSS while
   indexing with the 77 MB f2llm artifact, of which ~233 MB is model weights.
3. **Exact brute-force scan, no ANN** (approximate nearest-neighbor index: a
   graph/tree trading exactness for speed at 10M+ vectors). At ≤1M chunks a
   linear scan over a page-cached mmap is <10 ms; ANN adds RAM-resident graph
   structures and code for no latency win. Format must not preclude ANN later.
4. **Model swap is a hard gate.** Index refuses to mix vectors from different
   models/dims; the error must tell the user how to rebuild. The gate keys on
   the hashed `model_id` (§5.5), so same-weights-different-tokenizer is caught
   too.
5. **Every state-changing command prints telemetry**: files seen,
   skipped-unchanged by category, new chunks, total, elapsed, model id, chunk
   progress with ETA on a tty. No silent successes. **Every command reports
   per-stage timings in integer milliseconds** (`timings_ms`, §7.1/§7.2): a
   stage that did not run reports `0`, so "the model was not loaded" is a
   value to read, not a claim to trust. A single aggregate `seconds` was
   quoted against projections that never reconciled; the split is what makes
   a cost dispute answerable with one command.
6. **Unknown flag = hard error.** Flag-value policy is per class, as
   implemented (audited v0.7.1 — the previous text claimed a uniform
   "clamp with a visible warning" that was never true for every flag):

   | flag | out-of-range behaviour |
   |---|---|
   | `--k`, `--vector-weight`, `--lexical-weight`, `--chunk-max-chars` | clamp to range, `warning:` line on stderr |
   | `--per-file` | semantic special case: `0` **disables** the cap (documented meaning, not a clamp) |
   | `--threads`, `--attention-units`, `--chunk-overlap-lines`, `--embedder`, `--doc-title`, `--detail`, `--budget`, `--max-bytes` | hard error, exit 2 (§7.4 usage class) |

   Why the split: a clamped *weight* or *k* still answers the caller's
   question ("best 10 you can give me", "lean toward vector"); a rejected
   *mode selector* (`--embedder bogus`) or a value that would break the
   run's invariants (`--threads 0`, `--attention-units` below one chunk)
   means the caller asked for something that does not exist — silently
   substituting a different mode would run an experiment they did not
   design. Complete-with-clamp beats error-retry loops only where the
   clamped value is still the caller's intent.
7. **A read never creates state.** `search`/`status`/`drop` check for an
   existing index and fail fast (~2 ms) instead of creating `<root>/egr/`; a
   failed search must not make `status` later claim the root is indexed.
8. **Destructive intent must be unambiguous.** `drop` with neither a path nor
   `--all`, or with both, errors. The binary never guesses which the caller
   meant. The MCP layer enforces the same rule independently.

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

- The rowid map lives **inside** vectors.bin: DB and vectors are one atomic
  artifact and cannot drift as two files could. Rows need not be dense
  (`drop` removes rows by rewriting surviving bytes; rowids keep gaps).
- Vector quantization: symmetric int8 per dimension, two's complement (encode
  `round((v/scale).clamp(-1,1)*127) as i8`; decode `byte as i8 / 127 * scale`).
  Calibration scale per dim = max |value| observed at write time; stored in the
  header — meaningless separated from the file they calibrate. Dead dims
  (scale 0) stored as 1.0.
- Storage-quant error budget is separate from model-quant fidelity:
  int8-per-dim cosine error ≤ ~1/127 per dim by construction; do not quote the
  ONNX model's 0.9997 (that is the *model weights'* quantization) as a
  storage-fidelity figure.
- Writes are atomic: temp file + `rename(2)`. Structural validation at open
  (`validate()`): magic, sane dim, exact file-size match — a truncated/corrupt
  file errors with a rebuild instruction, never a panic.
- SQLite: `chunks` (path, line range, mtime, size, chunk hash), `chunks_fts`
  (FTS5, `porter unicode61`, **contentful** — body text lives in the FTS table
  and nowhere else; `content=''` is a known NULL-body trap, deliberately not
  used), and `files` (`path PRIMARY KEY, size, mtime, hash`) — the per-file
  content-hash row powering the incremental skip.
- **Embedding cache** (`chunk_vectors(key, model_id, dim, vec)`): key =
  blake3 of the **exact string handed to the embedder** (`chunk_input`, so
  ceremony applied), not of the raw body. A row is a hit only when key AND
  `model_id` AND `dim` all match — the key does not encode the model, so
  trusting it alone would serve stale vectors after a model or ceremony change.
  Consequence, by design: changing `--doc-title`, the model, or the tokenizer
  invalidates the cache and costs one cold pass. Rows not touched by a run are
  pruned. This is what makes a re-index cost only the chunks that changed; it is
  a cache, so deleting the rows is always safe.
- Rebuild strategies (both preserve EGR2 semantics byte-identically):
  - `index`: **streaming single-embed rebuild** — pages of ≤64 chunks
    (`VecBatch::MAX`, the constant that bounds RSS; do not "simplify" it back
    to load-everything). Pass 1 embeds once, accumulates per-dim max-abs and
    spills the fp32 rows to `vectors.spill`; pass 2 quantizes **from the spill**
    with no second inference. Measured effect of the spill: 25 s → 12 s on a
    16-chunk corpus, and it halves model work on any corpus.
  - `drop`: **row-copy rewrite** — surviving rows copied through the rowid map,
    no model call. O(n·dim) file I/O, independent of model.

## 4. Chunking (v1: deliberately naive)

- Split text into lines. Any line longer than the cap (default **2000
  characters**, not bytes — CJK/emoji minified lines) is hard-split into
  ≤cap-char pseudo-lines on UTF-8 char boundaries so line accounting stays
  consistent.
- Accumulate ~60 lines per chunk; when closing a chunk, prefer to end on a
  closing-brace line (`}`, `});`, `…};`) if one occurs within 120 lines of the
  target end.
- Whitespace-only spans never produce chunks.
- **A whole chunk is now independently capped at the same 2000 chars** (§9.8
  closed): a 60-line group of max-size pieces cannot emit a 242k-char chunk
  that the tokenizer would silently truncate. Configurable via
  `--chunk-max-chars` / `EGR_CHUNK_MAX_CHARS` (500..=20000); the piece cap and
  the whole-chunk cap are the same value by construction so they cannot
  drift. The range is the FLAG's range, not a promise the model will take it:
  the value must also fit the token limit (see `--max-tokens`) — the default
  2048-token limit caps it at 2016 chars.
- Off-by-one fixed: a piece at exactly the cap no longer keeps a trailing
  newline and emits `cap+1`.
- **No AST, no language detection.** This is the property that makes minified
  bundles work; do not "fix" it with tree-sitter.
- Measured cap sweep on the probe corpus (same query set, same binary):

  | cap | chunks | index time | peak RSS | semantic recall |
  |---|---|---|---|---|
  | 1000 | 53 | 16.5 s | 1.42 GB | 24/26 (92.3%) |
  | 2000 | 50 | 16.1 s | 1.42 GB | 24/26 (92.3%) |
  | 4000 | 47 | 17.2 s | 1.44 GB | 24/26 (92.3%) |
  | 8000 | 43 | 17.4 s | 1.44 GB | 23/26 (88.5%) |

  Conclusion: 2000–4000 is the safe band, 8000 measurably degrades recall, and
  the cap is **not** a speed lever on this corpus (almost no chunks fall
  between 2000 and 4000 chars). Default stays 2000.

## 5. Embedder contract

```rust
pub trait Embedder: Send + Sync {
    fn dim(&self) -> u32;
    fn model_id(&self) -> &str;   // persisted in DB meta; swap gate key
    fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    // Ceremony lives in the backend, not the call sites: the streaming rebuild
    // calls chunk_input in BOTH passes so rebuilds are byte-identical, and
    // search calls query_input before embedding.
    fn chunk_input(&self, path: &str, body: &str) -> String;
    fn query_input(&self, query: &str) -> String;
}
```

Selection: `--embedder stub|gemma|f2llm` (tier 3, session-scoped) beats
`EGR_EMBEDDER`; unset means **auto** — f2llm if its artifacts exist, else
gemma, else stub. Whatever is chosen is announced on stderr
(`embedder: f2llm-80m-q8 (<dir>)`), suppressed by `--quiet`/`EGR_QUIET=1`.

### 5.1 `stub`

Blake3-hash-seeded deterministic unit vectors over the full requested dim.
Purpose: exercise the full pipeline (dim, batching, normalization,
quantization, scan) with zero model dependencies. It is **not semantic** —
with the stub, retrieval quality is BM25-driven. Retained as the control arm of
the probe harness.

### 5.2 `gemma` — EmbeddingGemma-2, int8 ONNX

- Model: group-wise int8 export from `onnx-community/embeddinggemma-2-ONNX` —
  313 MB, third-party-measured 0.9997 minimum cosine vs fp32; locally probed at
  **0.999911 worst case** on our corpus with **7/7 ranking agreement**.
- **The export is the full multimodal graph.** Audio/vision towers ship in the
  artifact but are never executed: they are fed zero-length `[0, 512]` tensors
  (verified live: `sentence_embedding` `[1, 768]`, L2 norm exactly 1.000000).
  There is no text-only export. `model_quantized.onnx` is the **trunk plus
  lightweight per-modality projections (~15–30 MB)**, not the towers — the
  towers are separate files in the same repo (`audio_encoder*`, `vision_encoder*`)
  that we never download. All 313 MB of the trunk must be resident because ORT
  loads one session for the whole graph. The three multimodal inputs are
  MANDATORY graph inputs; omitting them fails the run.
- **The graph pools for us**: it exposes a `sentence_embedding` output (masked
  mean-pooled + L2-normalized, 768-dim). Do NOT re-pool `last_hidden_state`
  manually — the graph's pooling is definitionally correct for gemma's training
  recipe, and a manual path would be a duplicate that silently diverges.
- Output: 256 of 768 dims via Matryoshka truncation (MRL: the model is trained
  so leading-dim prefixes stay usable; **re-normalize after truncation —
  mandatory**, unnormalized truncation silently degrades ranking).
- Mandatory task prefixes (model is trained with them):
  - queries:  `task: code retrieval | query: {text}`
  - documents: `title: {filename} | text: {chunk}`
- Precision: fp32 activations; **never fp16** (NaN; documented by the card).
- Cost profile on the reference box: 24 layers, 512 hidden, 262k vocab.
  Measured ~800 tok/s. **This is the quality backend and it is expensive**:
  3.9× slower and 1.9× heavier than f2llm for +3.8 recall points (§10).
  Profiled share: attention 43%, FFN 38%, PLE 10%. There is no cheap win left
  in it — see §11.6.

### 5.3 `f2llm` — F2LLM-v2-80M, int8 ONNX

Shipped as the default backend (speed profile).

- Artifact: `models/f2llm80/model_int8.onnx` — **77 MB**, one file (no external
  data). Produced from `codefuse-ai/F2LLM-v2-80M` (BF16, standard `Qwen3Model`,
  no custom code) via `optimum-cli export onnx` → `quantize_dynamic`. The
  factory (Python/optimum) is not shipped; runtime is the same `ort` session as
  gemma. Loading: **233 MB RSS after load**.
- Two artifact-level transformations, both measured and both worth their risk:
  1. **Weight table quantized to int8** (ORT's quantizer skips the embedding
     table by default because `Gather` is not a matmul): 306 MB → 77 MB,
     load RSS 515 → 233 MB. Recall gate: 20/26 vs fp32's 19/26 — no regression.
  2. **`IsNaN → Where` NaN-repair guard removed** from all 8 layers and the
     mask sentinel changed from `-inf` to `-1e4`. The guard only fires on a
     fully-masked softmax row, which a *causal* model cannot produce (token 0
     always attends to itself). Measured: fidelity 1.19e-07 vs the original,
     +40% throughput, −55% peak RSS, and a degenerate all-masked row now yields
     a finite vector instead of NaN. The `-1e4` sentinel is the safety net: for
     real input `exp(-1e4 - max)` underflows to exactly 0 (identical to `-inf`),
     for the degenerate row it yields uniform finite weights.
- **Pooling is last-token, not mean** (`1_Pooling/config.json`:
  `pooling_mode_lasttoken: true`). Mean-pooling these weights produces
  meaningless vectors — the pooling is trained in. Last-token index is
  `len-1` of the *real* token ids (the row's own length), never `max_len-1` on a
  padded row: that is the highest-probability silent-garbage bug in this
  backend, and the code asserts it.
- 320-dim output; **no MRL truncation** (the model is already this small).
- Ceremony: queries use the card format `Instruct: {task}\nQuery: {query}` with
  `task` defaulting to `code retrieval`, overridable with `--query-task`.
  Documents are encoded **raw by default** per the card; **measured dissent:
  a `title: {filename} | text: …` prefix scored 22/26 vs 18/26 raw vector
  recall on our corpus**, so `--doc-title file` (the shipped default in
  `F2llmEmbedder`) wins on measurement and `--doc-title ""` restores the card
  behaviour. The measurement beats the card for *our* corpus; this is recorded
  as a deliberate divergence, not an oversight.
- Truncation: `max_length = 2048` forced (Qwen3 ships an unbounded
  `model_max_length`), same rule as gemma.
- **Non-finite output is a hard error**, naming the chunk path. This replaces
  the in-graph guard for every NaN source the graph cannot see (weights,
  kernels, future surgery): one pass over 320 floats per chunk.
- Hyper-geometry worth knowing (do not "optimize" without retraining): 8 layers,
  hidden 320, **head_dim 128** (6.4× the residual width — inherited from
  Qwen3-0.6B pruning), MLP expansion 6.4×, vocab 151,936 (61% of parameters,
  49M, in the embedding table). Attention cost is `S² × heads × head_dim =
  S² × 2048`; that quadratic term is why chunk length, not quantization, is the
  remaining speed lever.
- Measured: **1,935 tok/s** bucketed (vs gemma ~800), 4.2 s to index the
  42-file probe corpus.

### 5.4 Shared runtime rules

- **Two axes, deliberately independent**: a MODEL (weights, tokenizer, dim,
  pooling, ceremony) and a RUNTIME (what executes the forward). The model table
  is `src/models/registry.rs`; the runtime trait is
  `src/infer/mod.rs::InferenceRuntime` + `LoadedModel`. Adding a model is one
  registry entry; adding a runtime is one trait impl and every model that lists
  it gets it. Dispatch chains do not exist: `build_embedder` walks the registry,
  and `--embedder <typo>` lists the valid names from it.
- **`model_id` is runtime-independent** (§5.5). Same weights + same ceremony ⇒
  same identity under every runtime, so the identity hash never changes when a
  second engine is enabled; the numerics gate (ADR-001 §8) is what guards
  correctness instead.
- **The index records the runtime anyway.** `index` writes `meta.runtime`
  (`ort`/`burn`) before the first vector, and every open treats that value as the
  authority: a pin that contradicts it is a typed refusal naming both runtimes
  and both fixes (`crates/egr-core/src/commands/runtime.rs`). The two runtimes
  are **~0.95 cosine apart** (f32 vs int8), so one `vectors.bin` holding both
  would silently degrade every query. A pre-recording index is treated as `ort`
  — the compatibility choice for every index that exists today.
- **Tokenization, length bucketing, the attention budget, order restoration,
  normalisation and truncation evidence all live above the runtime**
  (`infer::embed_all`), so two engines see identical batch shapes and report
  identical evidence. A comparison between runtimes therefore differs only in
  the kernel.
- Runtime: **`ort`** — ONNX Runtime via the `ort` crate, in-process, statically
  linked. Session: `GraphOptimizationLevel::Level3`, intra-op threads = half the
  cores capped at 8 (`--threads` overrides). It is the embedder's default where
  the index records `ort` (or predates recording), and the judge's fallback
  (next bullet).
- Runtime: **`burn`** — burn 0.22, f32 from the official safetensors, linked
  only into the `egr-gpu` binary (which `egr` execs; the front end links no
  burn). One device: `vulkan` (the fused GPU seat). burn's portable CPU backend
  (`flex`) is **not a selectable device**: ORT owns the CPU seat, so the CPU
  story is exactly `--infer-runtime ort`. **`egr-gpu` always carries the full
  fused+autotuned stack; the JUDGE defaults to Vulkan** (§5.7a, 2026-11-24) and
  a FRESH index's embedder prefers it too when the machine can run it (§5.6).
  Asking for burn on a box with no usable Vulkan adapter, or with no `egr-gpu`
  binary beside `egr`, is a loud error naming the cause, never a silent
  fallback.
  Measured 2026-11-17 on the (since removed) flex CPU arm: burn vs an f32
  reference forward = min cosine 0.9999999 (gate 0.999), and ~4.9× slower than
  ORT int8 — that number is why ORT keeps the CPU seat.
  An important measurement for the gate's premise: **the int8 ONNX export itself
  sits at min cosine 0.937 from that same f32 reference** on this corpus. The
  burn port is the numerically exact arm; the int8 export is the lossy one
  (see `bench/f2llm-burn/quant_probe.py` for which op loses the most).
- Attention-unit budget: `batch_rows × max_len² ≤ 1_000_000` (`--attention-units`
  overrides). This is the RAM/speed knob for attention's quadratic term. At
  ~1,000-token chunks it permits 1 row per batch; raising it to 4M (the
  borrowed default, tuned for 400-token chunks) cost 2.24 GB → 0.89 GB and got
  *faster* when lowered, because ORT was thrashing its arena at large batch
  sizes.
- Tokenizer: the model's `tokenizer.json` via the `tokenizers` crate, with
  truncation forced explicitly.
- **Bucketed batching**: chunks are sorted by length and packed into batches
  that share a padded width. Measured 852 → 1,521 tok/s from this alone; naive
  padding to the longest chunk wastefully inflates every short row's attention
  grid. Faster than forcing static shapes (§11.7).

### 5.5 Identity, integrity, registry

- **`model_id` incorporates artifact identity**: `<name>:<blake3-16 of weights
  file>:<blake3-16 of tokenizer>`. Weights alone are insufficient — the same
  weights with a different tokenizer produce different vectors for the same
  text. The swap gate keys on this string; a hand-written label is not enough.
- The identity hash is **cached** in `models/<name>/.egr-identity` keyed on
  `(file, size, mtime_nanos)` — content-hashing 88 MB on every invocation cost
  ~250 ms against ~3 ms of actual query work. Any write changes mtime, which
  invalidates the cache; a corrupt/missing cache falls back to re-hashing, so
  the cache can only be faster, never wrong. Verified: a same-size byte flip is
  still detected and the swap gate still refuses.
- Artifact integrity: `models/<name>/SHA256SUMS` pins every load-bearing file
  and the loader verifies it (sha256, one read per file, no subprocess) before
  the first session, refusing mismatches. `SHA256SUMS.reference` lists optional
  artifacts (the fp32 ground-truth pair) and is **never verified on startup** —
  those files are not read by egr, and requiring 1.08 GB of dead weight would
  make the documented q8-only download fail to start.
- Registry rows are data (`src/models/registry.rs`): name, artifact dir + files
  **per runtime**, dim, ceremony `Kind`, pooling style, supported runtimes, and
  the open/identity functions. Adding a model must not require touching the
  storage, search, daemon or CLI layers — and it does not.
- Known wart, stated rather than hidden: `config::Backend` (the config-file
  vocabulary with `profile` expansion) is still a closed enum, so a new model
  needs one arm there. That is a file-tier parsing table, not a dispatch chain.

### 5.6 Which runtime each seat uses (2026-11-24)

Two seats, two defaults. An explicit `EGR_INFER_RUNTIME` (flag, env or file)
overrides both.

| seat | default | why |
|---|---|---|
| index EMBEDDER (`index`, `search`, `--judge embedder`) | **the index's recorded runtime**; a FRESH index prefers `burn` on Vulkan, else `ort` | warm daemon, `probe/corpus`, 50 chunks: burn **32.74 chunks/s** against ort-int8 **11.97** (2.7×), host RSS at batch **413 MB** against **1,097 MB**. The recorded value is the authority on every open because the two runtimes' vectors are ~0.95 cosine apart. |
| JUDGE (`quick` stage 2, hs1) | `burn` on Vulkan | measured 4-5x faster warm and ~290 MB less daemon RSS (`bench/hs-rerank-1/gpu-gate/`). |

Three rules make these defaults safe:

1. **No adapter, no GPU seat.** `infer::gpu::probe()` enumerates Vulkan
   adapters through the wgpu cubecl links, once per process. It exists because
   cubecl's device init panics — on its own worker thread, where `catch_unwind`
   cannot reach it — so a no-ICD machine would exit 101 with empty stdout
   instead of a JSON error (measured, `docs/REPORT-T4.md` §2.1). A `probe` miss
   falls back to ort with one stderr line.
2. **Weights-aware.** The burn seat reads `model.safetensors`, a second
   rendering of the ONNX pair that `SHA256SUMS` pins. With only the ONNX staged,
   an unpinned GPU choice downgrades to ort rather than to the embedder-judge
   fallback: a missing file must not cost quality (`judge::judge_runtime`,
   `infer::embedder_seat`).
3. **A pin is never overridden.** `--infer-runtime burn` on a box with no GPU
   is a named `NoAdapter` error (burn has no CPU device; `--infer-runtime ort`
   is the CPU answer), and `EGR_BURN_DEVICE=vulkan` with no adapter is the same
   error — never a CPU run reported as a GPU one.

The daemon owns the choice for its own machine: a `Score` request with no
`runtime` carries "your judge default", and the daemon resolves it with the
same function the client would. The client does not probe when a daemon answers.

## 6. Retrieval algorithm

1. Vector leg: mmap scan, cosine over dequantized rows → top `4 × k`
   candidates (the multiplier scales with the request; not a fixed 4000).
   Scoped (`--path`) variant checks row membership **before** the dot product
   (no scoring/allocation for out-of-scope rows), but traversal is still O(n)
   rowid lookups; a sorted-rowid jump index is deferred (§9.3). Top-k selection
   is `select_nth_unstable_by` then sort the k slice — O(n), not O(n log n).
2. Lexical leg: FTS5 `bm25()` (lower = better, negate) → top `4 × k`
   candidates (same rule); `--path` scope is a WHERE-clause predicate, applied
   inside both legs (never after candidate fetch — a post-filter starves fusion
   when out-of-scope matches crowd out in-scope ones). Scope matching:
   `path = ?1 OR path LIKE escaped(?1)||'/%' ESCAPE '~'` — separator-aware
   (never `x` matching `xyz`), wildcards escaped (never `a_b` matching `axb`).
3. Fusion: **weighted** reciprocal-rank fusion — each leg contributes
   `weight / (60 + rank)`, ranks only, raw scores ignored → top k.
   `--vector-weight` / `--lexical-weight` (0..=4, default 1.0 each) exist so an
   ablation is a flag, not a rebuild. Measured: setting the lexical weight to 0
   changes semantic recall by **zero** (17/20 at every weight), i.e. the two
   legs are not fighting. `--vector-weight 0` (lexical only) legitimately
   returns `no results` for a query whose terms never co-occur in one chunk —
   FTS5 ANDs terms — which is exactly the gap the vector leg exists to cover.
4. Output: rank, fused score, path, start line; `--show` prints the first 12
   body lines (human) or adds a `body` field (JSON).

## 7. CLI surface (agent-safe by design)

```
egr [--root PATH] [--json] [--quiet] [--no-daemon]
    [--embedder stub|gemma|f2llm] [--threads N] [--attention-units N]
    <command>

egr serve  [--detach] [--idle SECONDS] [--stop [--all]] [--socket PATH]
egr index  <path> [--force] [--no-ignore]
                  [--chunk-max-chars N] [--doc-title none|file|parent]
egr search <query> [--k N] [--path P] [--show]
                   [--vector-weight W] [--lexical-weight W] [--query-task T]
egr status [--fleet]
egr drop   <path> | --all
```

Full agent-facing contract: **`CLI.md`** (invocation, JSON shapes, error
envelope, measured timings, recipes). This section states the rules the code
must honor.

### 7.0 `serve` — the model daemon
`serve` is the only long-lived process (§2.1). Contract:

- **The subcommand is the user surface; the process is `egr-gpu`.** Since
  2026-11-26 `egr serve` replaces itself with the `egr-gpu` binary before doing
  any work of its own, argv forwarded verbatim, so exit code, stdout and stderr
  are that binary's. Same for `--check-burn` (five modes, owned by `egr-gpu`).
  The front end links no burn/CubeCL; that is what keeps an argv edit at seconds.

- **Holds** one session per resident `(model_id, runtime)`, each with its own
  tokenizer. Nothing else is cached: no store handle across requests, no result
  cache, no per-path memo tables, no corpus in RAM. Resident set must be flat
  under sustained load — that property is the reason it exists.
- **Schedules** all work arriving on its socket. Ordering, concurrency and
  batching are its decisions, and the measured-correct default is one session
  with **one serial queue and all cores per call** (§2.1). It may adopt a
  different policy only with measurements that contradict the 0.76×/0.58×
  results recorded there.
- **One instance per socket**, enforced by the atomic socket `bind()`
  (`EADDRINUSE` → clean exit). Two models coexist as residents in that one
  instance; two daemons only with an explicit `--socket`.
- **Dumb about semantics**: the socket carries work, not knowledge. Paths,
  chunking, fusion weights and ranking stay in the client, so a skewed daemon
  can only refuse, never answer differently.
- **Invisible when absent**: clients auto-spawn; if spawn or connect fails they
  run in-process. `--no-daemon` forces in-process. A daemon must never make egr
  less reliable than it was without one.
- **Observable when present**: `status` reports pid, uptime, socket path, model
  and RSS; `serve --stop` terminates it; `--idle` (default 300 s) exits on its
  own.
- **Fleet observability**: socket location is deterministic — the two default
  dirs above, BOTH scanned, because a daemon lives in whichever dir its parent
  process resolved — so no registry exists or is needed: the socket dirs ARE
  the truth. `status --fleet` lists every daemon found there (path, model,
  pid, uptime, RSS, requests served) via the `stats` control op — same ~2 ms,
  no queue wait — and `serve --stop --all` stops each daemon it answered,
  reporting every per-daemon outcome. `--all` is mutually exclusive with
  `--socket`, the same no-guessing rule as `drop <path> | --all`. Nodes that
  do not answer are reported ("not answering") and left alone, never
  unlinked: a refused node may be mid-start (the age-gate race), and a fleet
  report is a read. Zero daemons is exit 0 with an explicit empty answer.
  Daemons on an explicit `--socket` outside the default dirs are not swept;
  a filesystem-wide scan would be slow and permission-noisy — probe one with
  `status` + `EGR_SOCKET`.
- **Bounded by a payload-derived deadline, not a constant.** One round trip gets
  `max(30 s, approx_tokens / 480)` (bytes/3 as the token estimate, 480 tok/s ≈
  4× slower than the measured 1,935 tok/s). A constant 30 s was sized on the
  search path (one ~15-token query) and applied to `index`, where one page is up
  to 64 × ~700 tokens = 44,800 tokens = **23.2 s** — 77% of the budget before
  any margin, and over it for `--chunk-max-chars 20000` or dense text. Both
  socket directions share the deadline, and an expired deadline on a page
  continues in-process instead of aborting the run (§2.1: the daemon may never
  make the tool less reliable than in-process). The first expiry abandons the
  daemon for the rest of the run — the deadline already carries a 4× margin,
  so a second expiry means the daemon cannot keep up and re-probing would burn
  a full deadline per page — and `timings_ms.fallback_pages` (always present,
  0 = no page fell back) counts the pages embedded locally, so
  `via_daemon: true` (= "started on the daemon") with `embedder_load: 0` can
  never misrepresent a mixed-provenance run as a clean daemon measurement.

**Implemented (v0.5.3), and the choices the spec left open:**

- One request per connection (4-byte BE length + UTF-8 JSON), not persistent
  connections: the daemon keeps no per-client state, so a persistent connection
  would buy nothing but a liveness state machine and a drain step. Measured
  cost of the connect+accept pair is tens of microseconds against a 4–12 ms warm
  query.
- Control ops (`ping`/`stats`/`shutdown`) are answered on the **listener**
  thread, not the queue: `status` must not wait behind an index batch, and
  `--stop` must always get an answer. Only `embed` enters the serial queue.
- Shutdown **drains** what the daemon already accepted; a signal does not (the
  in-flight call finishes, queued callers fall back in-process).
- The listener is woken by the worker's self-connect when it exits (idle, signal,
  or drained queue). A flag is set *before* that connect — the ordering is the
  handshake; see `Worker::worker_done`.
- Socket owner: directory `0700`, socket `0600`. An existing `$XDG_RUNTIME_DIR/egr`
  that is group/world-accessible is refused (a stranger could pre-create the
  path); an explicit `--socket` parent is the user's choice and only warns.
- A non-socket file at the socket path is reported and kept, never unlinked:
  `connect` answers `ECONNREFUSED` for any non-listening path, so the probe
  alone cannot distinguish "dead socket" from "someone's file".

### 7.1 Indexing

- Incremental: skip a file only when `(path, size, mtime, blake3,
  ceremony-digest)` all match the files table — content-hash wins over
  `(size, mtime)`, so a same-size edit with a restored mtime still
  re-indexes, and the **ceremony digest** (`ceremony::document_digest`,
  0.8.0: blake3 over the effective `--doc-title`, `--chunk-max-chars`,
  `--chunk-overlap-lines` and the backend kind) makes a changed chunking or
  document ceremony re-chunk and re-embed without `--force`. A pre-0.8.0
  row has no digest; NULL reads as "unknown" and re-embeds — never a
  confident skip over inputs that cannot be named. `query_task` is
  deliberately not in the digest: it shapes queries, not documents; the
  index records it separately and `search` warns on a mismatch.
  `model_id` invalidation stays where it was: the `meta` swap gate
  hard-errors before any skip is consulted.
- **Pruning compares kind, not existence**: a stored path is removed when it
  is no longer a *regular file* — deleted, replaced by a directory, or
  unreachable because a parent became a file. A symlink to a file is kept; any
  other stat error (permissions, I/O) is transient, so the row is kept.
- Hard limits: 32 MB per file; files containing NUL in the first 8 KB are
  treated binary and skipped. Every skip is **counted and named** by category
  (binary / too-big / non-utf8 / failed / pruned) in telemetry.
- **Ignore rules**: `.gitignore`, `.ignore`, `.rgignore` and global git excludes
  are honored via the `ignore` crate (ripgrep's walker). Exclusion happens at
  **walk time** (so `files_seen` never counts index artifacts — the old
  retain-after-walk double-count was a telemetry lie).
- **An explicitly named target always wins**: `egr index .env` indexes a
  gitignored file; `egr index node_modules` walks an ignored dir. Naming a path
  on the command line is unambiguous intent. `--no-ignore` disables the whole
  filter stack for a full walk.
- Walk excludes: the index dir `<root>/egr` (exact prefix), `.git` (component),
  and `target/` **only at the walk root** (a nested `target/` is user content
  and is indexed). The tool's own name is never excluded — a directory named
  `egr` is indexable.
- **Index root defaults to the target**, not the cwd: `egr index /proj` writes
  `/proj/egr/`, so a later `egr search --root /proj` finds it. `--root` still
  overrides. Before this rule, `cd /tmp && egr index /other/path` wrote
  `/tmp/egr` and the follow-up search reported an empty index.
- `--root` is canonicalized once at startup; every path comparison (walk
  exclusion, `--path` scope, `drop` candidates) operates on absolute paths —
  relative-vs-absolute mismatch was a three-round bug class, killed at the
  boundary.
- Live progress on a tty: `scanning N/M files`, `embedding N/M chunks (pct) eta
  Ns`. Suppressed by `--json`/`--quiet`/non-tty so machine output is never
  polluted.
- **`timings_ms` splits the run** (§2.5): `walk` (scan + read/chunk/store +
  prune), `embed` (inference only; `embed_calls` = batches), `vectors` (cache
  probes, fp32 spill, quantize, EGR2 write/fsync, prune), `embedder_load`,
  `session_load`/`tokenizer_load` (split of the load), `store_open`, `total`.
  `seconds` keeps its historical meaning (file loop through end of command) for
  compatibility. The stages do not sum to `total`: the residual is the `--force`
  wipe, output formatting and process teardown — named where it has a name,
  left in the residual otherwise, never folded into a stage that does not
  perform it. Human mode prints the same numbers as one `timings:` line on
  stderr, suppressed by `--quiet`.
- `--force` validates the target and canonicalizes **before** wiping anything,
  and removes the index dir with `remove_dir_all`.

### 7.2 Searching

- `k` clamps to 1..=100 with a visible warning.
- **Empty or whitespace-only query is an error** (exit 1). It used to return
  two arbitrary files at rank 1–2 with a confident score — the worst failure
  shape for a caller. A query with no *keyword* tokens but real content
  (emoji, CJK symbols) is allowed and warns that only the vector leg will
  answer.
- `--path` resolves against `--root` (not the process cwd); a vanished
  `--path` returns empty results (exit 0: the §7.4 success object with
  `results: []` in `--json` mode, `no results` in human mode), never an
  error.
- **`timings_ms` is always present** (§2.5) with one key per stage:
  `embedder_load`, `session_load`/`tokenizer_load` (the split inside the load),
  `store_open`, `query_embed`, `vector_scan`, `lexical`, `resolve`, `daemon`,
  `via_daemon`, `total`.
  **Zeros are the contract**: `--vector-weight 0` must report
  `embedder_load=0 query_embed=0 vector_scan=0`, `--lexical-weight 0` must
  report `lexical=0`. That is how a caller proves a leg was skipped instead of
  inferring it from a suspiciously fast total (a regression where the model
  loaded on lexical-only queries was invisible without it). **`daemon` and
  `via_daemon` are the same contract for the daemon**: `via_daemon: true` with
  `embedder_load: 0` says the vectors came from another process, and
  `daemon: 0` with `via_daemon: false` says no socket was used. `total` covers the
  search command itself; clap parsing, config load and process start happen
  before dispatch. Human mode prints one `timings:` line on **stderr**, never
  stdout, suppressed by `--quiet`. The unit is integer milliseconds, so a stage
  that ran in under 1 ms is indistinguishable from an elided one; the
  `embedder_load` key is what disambiguates (0 = no backend was built).
- A read never creates state (§2.7): an unindexed root fails in ~2 ms naming
  `egr index`, without loading a model.
- **A zero fusion weight removes the leg's work, not just its rank**:
  `--vector-weight 0` builds no embedder (backend-free `Store::open_existing`),
  embeds nothing and scans nothing — ~5 ms cold, not ~700 ms; `--lexical-weight
  0` skips the FTS query; both zero is an error. Query terms are **prefix**
  terms (§9.5), so `getUser` matches `getUserById`.
- `status` compares the vector header against the DB on **count and dim**; a
  stale-dim file with a matching count is `inconsistent` with a
  `vectors_mismatch` reason (every cosine would use the wrong width).

### 7.3 Dropping

- `egr drop <path> | --all` — exactly one. Neither, or both, is an error;
  `egr drop x --all` previously wiped everything and dropped the named path.
- Resolves its argument against stored index paths (canonicalize →
  root-joined → raw), so it works on files already deleted from disk; a path
  that was never indexed errors loudly.
- Never embeds: the vector file is rewritten from the DB rowid map.

### 7.4 Error contract (the agent-facing part)

With `--json`, **every** failure — including bad argv and flag validation —
prints exactly one object on **stdout** and exits nonzero:

```json
{"error":{"message":"not indexed: /x — run `egr index <path>` first",
          "hint":"run `egr index <path>` for that root first"}}
```

- exit `1` = command failure (a searchable request the index/daemon could not
  answer), exit `2` = usage error — the invocation was malformed, whether
  clap rejected the flag **name** (unknown flag, missing subcommand) or the
  value validator rejected the flag **value** (`--embedder bogus`,
  `--threads 0`, `--detail zzz`). One class, one code: an agent that
  branches "exit 2 = fix my argv and retry" must not have to know which of
  the two layers caught the mistake (value errors exited 1 before v0.7.1
  and misrouted exactly that agent).
- `message` is the full developer-facing reason (anyhow cause chain included).
- `hint` is the actionable next step, **stable across commands** by error class
  (empty query / not indexed / model mismatch / inconsistent / not accessible).
- stderr still carries the human rendering; stdout carries only the documented
  object on success and only the error object on failure.

## 8. Sizing (why this is enough)

- 320-dim int8 = 320 B/vector (f2llm) or 256 B (gemma @ 256d): 1M chunks =
  320 MB / 256 MB — fits the page cache on both target machines.
- Scan cost at 1M × 320d ≈ 10 ms scalar; SIMD later if measured need.
- Model memory: f2llm 233 MB resident, gemma ~1.3 GB peak while indexing.

## 9. Known gaps

Closed since v0.1 — recorded so they are not re-opened as findings:

- ~~§9.2 no `.gitignore` parsing~~ — closed (§7.1).
- ~~§9.6 no MCP server~~ — closed (§13).
- ~~§9.8 whole-chunk cap / silent truncation~~ — closed (§4); truncated chunks
  are now counted and warned, not silent.
- ~~phantom index dir on failed search~~ — closed (§2.7).
- ~~`egr serve` specified but not built~~ — **closed in v0.5.3**: `src/daemon/`
  (socket/bind/worker) plus `src/remote.rs` (client) and `src/proto.rs` (wire
  format) implement §2.1/§7.0 as specified — one session per resident, one
  serial queue, `bind()` as the mutex, auto-spawn with an in-process fallback,
  `status` observability, `--stop`, `--idle`. Measured on coldwarm (128 chunks,
  f2llm-80m): cold in-process search 487 ms (`embedder_load` 479) vs warm
  daemon-served 4–12 ms, and daemon RSS flat at 232 MB over 27 requests. The
  scheduling policy was re-confirmed by construction, not re-measured: the
  implementation has no thread pool and no batcher to measure. Still open
  below: the *deduplication* of concurrent identical queries (25 parallel
  searches for one string each pay one inference apiece; a single-flight cache
  would be per-request state, so it is deliberately absent).

Still open, honestly stated:

1. ~~Vector rebuild is full-rebuild semantics~~ — **closed in v0.4.1** (`9feb7f1`): `rebuild_vectors_cached` keys `chunk_vectors` on the blake3 of the *embedded* text (ceremony applied) gated by `model_id`+`dim`, so only misses are embedded. Measured 20.2 s → 0.01 s warm, and a one-file edit re-embeds one chunk. A ceremony or model change invalidates the whole cache by construction (desired: stale vectors cannot be served).
1. **Single-flight is not implemented**: N concurrent identical queries pay N
   inferences in the serial queue. Deliberate — the cache that would fix it is
   per-request state in the daemon, which §2.1 forbids, and the measured cost
   of *batching* independent requests was already 0.58×.
2. **Scoped vector traversal is O(n)** in rowid lookups (arithmetic skipped,
   §6.1); sorted-rowid jump index deferred.
3. **`resolve()` runs one query per result id** (N ≤ 100; acceptable).
4. **No watch mode** (staleness handled by per-run incremental diff).
5. **FTS5 query surface is deliberately narrow**: raw queries are split into
   alphanumeric tokens, each quoted and made a **prefix term** (`"token"*`, the
   star outside the quotes), and ANDed (`html.parser` → `"html"* "parser"*`), so
   punctuation can never reach FTS5 as syntax and `AND` cannot leak. Prefix
   matching makes partial identifiers findable (`getUser` → `getUserById`) and
   porter still stems (`running` → `runs`); the cost is looseness (`cat` also
   matches `category`). No phrase search, no boolean operators, no column
   filters. A query with no word characters skips the lexical leg; a zero fusion
   weight skips that leg's work entirely.
6. **EGR2 `open` validates structure but not rowid semantics** (ascending,
   unique, > 0). The map is the last line of defense against DB/vector drift
   and should assert them.
7. **`drop --all` and history**: committed index artifacts in early git history
   (absolute /tmp paths) must be scrubbed with `git filter-repo` before any
   public release.
8. **No config file yet.** Backends and knobs are selected by flags/env only.
   A TOML tier (`profile = "speed" | "quality"`) is designed but unbuilt; it
   only earns its existence now that there are two real backends to choose
   between.
9. **MCP `index` inherits the 1800 s default timeout**; a very large tree needs
   `EGR_MCP_INDEX_TIMEOUT`. Not wrong, just a known ceiling.
10. **Gemma's 8k context is unused** — chunks are ~500 tokens. Feeding it
    longer text would need a different chunker; not planned.
11. ~~`status --check` staleness reporting~~ — **built 2026-11-24.** `egr status
    --check` compares every indexed file's stored `(mtime, size)` against the
    live tree and reports `fresh`/`changed`/`deleted`/`unknown` counts plus the
    non-fresh paths (`stale` object in `--json`). Read-only: it opens the index
    with `open_existing`, so it never creates `<root>/egr/` (constraint 7). No
    `indexed_at` timestamp was added — the per-file `mtime` already answers
    "when did we last see this file", and a second clock could disagree with it.
    Live-file validation on the indexed `search` path remains unbuilt.

## 10. Probe harness (the model gate)

Run it: `EGR_PROBE_F2LLM=1 probe/run.sh` (release binary; indexes the corpus
once per backend — ~3 min for all three, and it will pin all cores, so run it
alone).

Corpus is committed and self-contained (`probe/corpus/`): a single-line 12 KB
minified bundle, source files, ops configs, scripts, prose docs, CSV/TSV/log
data, plus filler files so k=10 is a meaningful fraction. Ground truth is
`probe/queries.tsv`: **50 queries** across semantic, lexical and log
categories, each naming the file that must appear in the top 10 (a row may
accept several equally-correct answers, joined by `|`).

The script enforces ground-truth honesty **before** measuring: every semantic
query must share **no qualifying token** (≥3 chars, common stopwords excluded)
with its answer file, checked case-insensitively against the indexed text;
every lexical query must literally contain all of its tokens. A violation
aborts the run — the semantic half cannot silently become a lexical test.

PASS bar: the real backend must beat the stub by **≥15 recall@10 points** on
the semantic half; the lexical half must not regress.

**Measured 2026-11-10, release v0.4.0, k=10:**

| backend | semantic recall@10 | lexical recall@10 | index time | search (cold) |
|---|---|---|---|---|
| stub | 7/26 (26.9%) | 24/24 (100%) | — | — |
| gemma-2-q8 | **24/26 (92.3%)** | 24/24 (100%) | 17.4 s | 1.17 s |
| f2llm-80m-q8 | 23/26 (88.5%) | 24/24 (100%) | **4.2 s** | **0.59 s** |

Delta vs stub: +65.4 points (bar 15). Lexical: +0.0. **PASS.**

The default is f2llm despite losing one query, because it wins every cost axis
2–4×: 4.1× faster indexing, 2× faster search, 4× smaller artifact, 1.9× less
RAM. For a tool whose premise is "drop it on the i3 and it runs," one recall
point is the right trade. Gemma remains available via `--embedder gemma` for
recall-critical work.

Honest caveats: (a) the semantic half is *designed* to be the hard tail —
deliberately oblique paraphrases — so 88.5% is a stress result, not a typical
one; (b) f2llm's 3 misses are phrasing limits of a 31M-compute-parameter model,
not harness artefacts; (c) the stub's score moves when chunk boundaries change
(its vectors are hash noise), so only the *delta* is meaningful.

## 11. Rejected-alternatives ledger

Audit these with new evidence, not preference. Every entry below was measured
or read from source, not assumed.

1. **Vector DB / sqlite-vec extension**: per-row BLOB decode vs flat-file
   zero-copy; a DB buys nothing at our scale and dims the hot path.
2. **ANN indexes (HNSW etc.)**: wrong side of the scale math (§8).
3. **In-memory vector storage**: the multi-GB RSS failure mode; mmap has
   identical warm latency with eviction semantics.
4. **Contentless FTS5 (`content=''`)**: NULL body selects — trap, avoided.
5. **fastembed crate**: model-zoo lag; would not have had gemma or f2llm.
6. **burn-onnx / burn-flex**: readable source says it *does* support
   `MatMulInteger` + `DynamicQuantizeLinear` and *does* coalesce attention into
   one node (which ORT's CPU EP does not) — the earlier "can't load our model"
   claim was wrong. Still rejected: it **bakes weights at build time**
   (`build.rs` → native code), which breaks the swappable registry, and its
   int8 CPU backend has no published benchmark against ORT's MLAS kernels.
   Re-open only with a measured win.
7. **Static shapes / onnxsim**: collapses 2,442 nodes → 833 (`Shape` 128→0,
   `Unsqueeze` 264→19, `Gather` 111→2) but forces `batch=1`, so batching dies:
   measured 1,000 tok/s vs 1,935. Node count is not the bottleneck. A symbolic
   batch variant reaches 1,066 nodes and still loses to bucketed batching.
8. **OpenVINO execution provider**: works on this CPU (`avx_vnni` supported) and
   is **34% faster on fp32** (1,119 vs 834 tok/s) — proving its compiler does
   fuse better. But at int8, the precision we ship, it is **12% slower** than
   ORT (1,702 vs 1,935), and it adds an ~80 MB C++ runtime plus an FFI
   boundary. Rejected on the measured int8 number.
9. **`ort` alternative backends (`ort-tract`, `ort-candle`)**: genuinely
   drop-in (one Cargo feature + `ort::set_api()`), and tract would remove the
   linked C++ runtime. Expected outcome is **slower** inference, not faster —
   tract's pitch is portability, not quantized throughput. Worth a 20-minute
   probe if binary size or cross-compile ever becomes the binding constraint;
   not worth it for speed.
10. **GGUF / llama.cpp**: would deliver 5- and 6-bit block quantization, which
    ORT has no kernel for (it does 2/4/8 only). But GGUF is a container, not a
    runtime — it means shipping llama.cpp as a second binary, against the
    single-binary shape. And 8-bit blockwise already measured cosine 0.9994 at
    81 MB, so the 5/6-bit sweet spot solves a solved problem.
11. **PyO3 / Python CLI**: measured 0.13 s interpreter init against a 530 ms
    total, and it adds a `libpython` dependency to a static binary that must
    run on the i3. Python is used where it belongs: the one-time model factory
    (`optimum` export + quantization) and throwaway probes, neither of which
    ships.
12. **Fused attention in-graph (ORT `GroupQueryAttention`)**: the CPU EP *does*
    ship the kernel (earlier "none" was checking the optimized graph, not the
    kernel registry). Measured on our geometry: decomposed 7.65 ms/layer vs
    fused GQA 6.53 ms/layer = 1.17×, and attention is ~26% of runtime after the
    NaN-guard surgery, so **~4% end-to-end** — not worth a custom export plus
    KV-cache plumbing. The fused kernels are fp32-only, which is fine since the
    projections already output fp32.
13. **`flash-attention-cpu` (Rust crate)**: a real pure-Rust AVX2/AVX-512
    tiled online-softmax implementation, but it takes raw Q/K/V arrays. Using it
    means cutting attention out of the ONNX graph and doing two memory
    round-trips per layer — the copying would likely cost more than it saves.
14. **QDQ re-quantization**: requires `quantize_static` + a calibration set
    (the dynamic quantizer has no format switch). Built properly with 50 corpus
    chunks as calibration: **cosine 0.58 worst / 0.75 median** — not noise,
    a different function. Calibration-derived activation ranges do not fit this
    model; the dynamic per-token scheme does. Closed on measurement.
15. **Unsloth Dynamic quants**: their runtime is llama.cpp-only (see 10), and
    their quality claims are benchmarked on generative perplexity, not
    embedding fidelity. The *technique* (mixed precision protecting outlier
    tensors) is the same idea as group-wise scales, already applied.

## 12. Audit checklist (for the reviewer)

1. Does every code path honor §2? In particular: is the 32 MB cap checked
   before reading? does `drop --all` clean WAL sidecars? does `--force` handle
   a half-deleted index dir? can any read path create state (§2.7)?
2. Are §9 gaps accurately stated — any gap *not* listed?
3. Storage: does the vector file written by `rebuild_vectors_streaming_with_progress`
   (index path) and `rebuild_vectors_from_db` (drop path) match the §3 byte
   layout exactly (offsets, LE, scales)? Note `store::write_vectors` survives
   only for the empty-file case (`drop --all`).
4. EGR2 rowid map: does every row have a map entry, and are rowids unique and
   > 0 across every write path? (There is deliberately **no** row-order
   invariant — the map exists so deletions can leave gaps; do not "fix" the
   code to restore density. §9.6 is the open assertion gap.)
5. Chunker: do the §4 invariants hold on adversarial input (empty file, only
   whitespace, 500k-char line, CJK long lines, exactly-cap piece, no trailing
   newline)?
6. CLI: does an unknown flag hard-error? Do `k=0`/`k=100000` clamp? Does every
   failure in `--json` mode print the §7.4 envelope on stdout? Is `drop` with
   both or neither argument refused?
7. Backends: are the two models' pooling/ceremony correct per §5 (gemma uses
   the graph's `sentence_embedding`; f2llm uses last-token at `len-1` of the
   real ids)? Does the swap gate reject a changed tokenizer, not just changed
   weights?
8. Anything in the code that contradicts this spec is a finding; anything in
   this spec the code ignores is a finding.

## 13. MCP server (`egr-mcp/`)

A FastMCP (stdio) wrapper exposing exactly four tools over the same verbs.
Ships separately from the binary because it needs a Python runtime; the binary
does not.

| tool | maps to |
|---|---|
| `search(query, root?, path?, k=10, show=False)` | `egr search --json` |
| `index(path, root?, force=False, no_ignore=False)` | `egr index --json` |
| `status(root?)` | `egr status --json` + `egr --version` |
| `drop(path?, all=False, root?)` | `egr drop --json` |

Rules the wrapper must keep (each has a test):

- **No shell.** argv lists only.
- **Timeouts everywhere, no retries** — a retried `index` doubles the work.
- **Prefer the structured error** (§7.4) over the stderr tail, so `hint` reaches
  the agent; fall back to stderr for older binaries.
- **Never invent destructive intent**: `drop` requires exactly one of
  path/all and rejects the rest at the wrapper, independently of the binary.
- **Body truncation** to 2000 chars per result with a `truncated` flag, so one
  tool result cannot blow the caller's context.
- `k` clamped 1..=100 in the wrapper too.
- Verified: 29 tests against the real binary; live in-memory MCP round trip
  returns structured content for all four tools.

## 14. `quick` — one-shot, no-index retrieval (v0.6.0+)

`egr quick <QUERY> <PATH>` answers a semantic query over a tree that has
**never been indexed**: walk, chunk, rank, print, exit. No index directory is
created (a read must never create state, §2.7 — doubly so for a command whose
whole value is touching a foreign tree), nothing is written into the target.
It exists for trees you will not query twice, where `egr index` costs minutes
and the cache cannot amortize them.

Contract points (full flag surface and JSON shapes: **CLI.md §quick** — that
section is normative for flags and output; this section states the rules the
code must honor):

1. **Two-stage cascade, measured.** Stage 1 — a static filter
   (`potion-code-16M-v2`, 16 MB, ~880 chunks/s, order-blind, no attention)
   scores EVERY chunk; a union of static top-K and a transient BM25 top-N
   (deduped, default cap 28) is kept. Stage 2 — the normal embed backend
   reranks the survivors over ~110-word slices in ONE `embed_batch` call, so
   a warm daemon pays off. The cascade is what makes index-free possible: the
   static pass is cheap enough to score the whole tree and the expensive
   model only ever sees the survivors.
2. **Knobs are flags, never consts** (flag > env > default, `EGR_` twins):
   `--rerank-slice-words` (default 110, `0` = whole chunk), `--union-cap`
   (default 28), `--static-depth` (`auto`: 15 identifier / 25 natural
   language, deterministic query-shape routing), `--bm25-quota` (`auto`:
   10 / 0 — equal-weight fusion measured 4× worse on paraphrases). None
   enters `ceremony::document_digest`: quick persists nothing, so there is no
   cache key a change could miss; `--rerank-slice-words` changes embedded
   text and is exempt for exactly that documented reason.
3. **Strict per-file cap** (`--per-file`, default 1, `0` disables): at most N
   chunks per distinct path, later duplicates **dropped, never backfilled**,
   counted in `suppressed_same_file`. Deliberately different from
   `search --per-file` (default 3, backfilling): search promises k rows from
   a known index and backfill protects that recall; quick ranks a never-seen
   tree where a backfilled duplicate spends a top-k slot on a second chunk of
   an already-listed file (measured: 71 of 1123 CoREB queries had one doc at
   two ranks inside one top-10 before this cap). Do not "harmonize" the two
   without re-reading this.
4. **Budget and memory gates run before any body is read** — a pass-1 census
   (stat only, nothing retained) projects the run against `--budget`
   (default 10 s) and `--max-bytes` (default 64 MB) and aborts with an
   actionable error (~1 s on a 15 GB tree). Never subsamples — a recall lie.
   Retained text exists exactly once (one arena; chunks are `(offset,len)`
   into it); peak RSS is O(retained text + models), ~197 MB on a 2 MB tree.
5. **`--fast`** skips stage 2 entirely (`mode: "static-only"`, `rerank=0
   embedder_load=0` in `timings_ms` — the zero-means-elided contract, §7.2):
   a quick-look mode under potion-cosine ordering, not an adjudication mode.
6. **The stage-2 reranker seat is decided by egr's own eval gate**, never by
   public leaderboards alone — every strong-looking candidate so far was
   contaminated or in-domain on the benchmarks that made it look good
   (f2llm: CoIR zs50; LateOn: cosqa/csn verbatim in its training data).
   Quality verdicts cite committed rank files under `bench/`; RAM and latency
   claims must be measured in the shipped Rust path (a Python probe's peak
   includes an interpreter the binary never pays).
7. Walk behavior matches `index` exactly (same walker, same ignore stack,
   skip categories counted and named); an all-binary tree is exit 1 with
   counts, never exit-0 "no results".

7. Walk behavior matches `index` exactly (same walker, same ignore stack,
   skip categories counted and named); an all-binary tree is exit 1 with
   counts, never exit-0 "no results".