//! The argv surface: `Cli` and the `Cmd` subcommand enum.
//!
//! Split out of `main.rs` when that file reached its 35,840 B cap (AGENTS.md
//! "Hard rules"). Pure move: every doc comment here IS the `--help` text, so
//! nothing was reworded. `main` still owns dispatch; this module owns only what
//! clap parses.

use clap::{Parser, Subcommand};
use std::path::PathBuf;

use egr_core::commands;

#[derive(Parser)]
#[command(
    name = "egr",
    version,
    about = "embedding grep: hybrid BM25+vector semantic search"
)]
pub(crate) struct Cli {
    /// Index root (default: for `index`, the target itself; otherwise the cwd).
    /// Chunks live in <root>/egr/.
    #[arg(long, global = true)]
    pub(crate) root: Option<PathBuf>,

    /// Machine-readable JSON on stdout (agent/MCP paths). Human telemetry
    /// stays on stderr so pipelines can consume stdout safely.
    #[arg(long, global = true)]
    pub(crate) json: bool,

    /// Suppress the `embedder: … (auto: …)` line and other status chatter.
    #[arg(long, global = true)]
    pub(crate) quiet: bool,

    // ---- session-scoped override knobs (SPEC §5 tier 3) ---------------------
    // These set the same variables the probe harness uses, so an ablation is
    // `egr --embedder gemma search …` instead of `EGR_EMBEDDER=gemma egr …`.
    // A flag always wins over the environment. Nothing is persisted: the next
    // invocation without the flag is back to the config default.
    /// Force an embedding backend: stub | gemma | f2llm (default: auto).
    #[arg(long, global = true, value_name = "NAME")]
    pub(crate) embedder: Option<String>,

    /// Which inference runtime executes the forward: ort | burn (default: ort).
    /// `burn` needs a binary built with `--features burn-rt`; asking for it on a
    /// default build is a loud error naming the feature, never a silent
    /// fallback. The runtime is NOT part of the index's model identity: same
    /// weights and ceremony ⇒ same `model_id`, so switching runtimes never
    /// forces a re-index (the ADR-001 §8 gates cover the numerics).
    #[arg(long, global = true, value_name = "RT")]
    pub(crate) infer_runtime: Option<String>,

    /// ONNX intra-op threads (default: half the cores, capped at 8).
    #[arg(long, global = true, value_name = "N")]
    pub(crate) threads: Option<usize>,

    /// Attention-unit budget, batch_rows × max_len² (default 1_000_000).
    /// Lower it to cap peak RAM on long chunks.
    #[arg(long, global = true, value_name = "UNITS")]
    pub(crate) attention_units: Option<usize>,

    /// Per-text token cap (1..=the model's positional ceiling; default 2048).
    /// A text over the cap is REFUSED with the arithmetic, never silently
    /// cut, unless --allow-truncation is given. `EGR_MAX_TOKENS` is the env
    /// form. Raising it is a quadratic RAM/time decision (attention is O(S²));
    /// --attention-units bounds the batch a row is packed into, not one
    /// oversized row.
    #[arg(long, global = true, value_name = "N")]
    pub(crate) max_tokens: Option<usize>,

    /// Opt into lossy embedding: cut a text that exceeds the token cap
    /// instead of refusing, and report how many were cut (`index --json`
    /// grows a "truncated" count). Deliberately has no config-file form: an
    /// escape hatch must not be persistable by accident.
    #[arg(long, global = true)]
    pub(crate) allow_truncation: bool,

    /// Chunk overlap in lines between consecutive chunks (0..=20, default 0).
    /// A phrase straddling a chunk boundary is otherwise invisible to both
    /// chunks. Changing it changes the ceremony digest in the files-table
    /// skip key, so a re-index re-chunks without --force (0.8.0).
    #[arg(long, global = true, value_name = "N")]
    pub(crate) chunk_overlap_lines: Option<usize>,

    /// Run embedding in-process, even when `egr serve` is available.
    /// `EGR_NO_DAEMON=1` is the same request without argv (SPEC §7.0).
    #[arg(long, global = true)]
    pub(crate) no_daemon: bool,

    /// Numerics gate between runtimes: embed the probe corpus through two
    /// runtimes and report the worst cosine (ADR-001 §8 gate 1, >0.999).
    ///
    /// f2llm: `vs-ref` is the gate (f32 reference), `vs-ort` the informational
    /// int8 comparison. gemma: `gemma-vs-port` is the gate (probe reference at
    /// 768), `gemma-vs-ort` the informational q8 comparison at the 256-wide MRL
    /// slice. `gemma-bench` is the throughput/anchor probe (bench shapes, tok/s,
    /// VmHWM, and the first vector when EGR_BENCH_DUMP is set) — it is what the
    /// fused-vs-unfused null test compares across two builds of one commit.
    /// Requires a `--features burn-rt` build for the burn side; on a
    /// default build it fails naming the feature. Prints one JSON object in
    /// --json mode and exits 1 when a GATE is below tolerance.
    #[arg(long, global = true, value_name = "MODE", value_parser = ["vs-ort", "vs-ref", "gemma-vs-ort", "gemma-vs-port", "gemma-bench"])]
    pub(crate) check_burn: Option<String>,

    /// Omitted only by `--check-burn`, which is a whole-process mode rather
    /// than a command over a root.
    #[command(subcommand)]
    pub(crate) cmd: Option<Cmd>,
}

#[derive(Subcommand)]
pub(crate) enum Cmd {
    /// Index a file or folder (incremental by size+mtime; prunes vanished files).
    Index {
        /// File or directory to index.
        path: PathBuf,
        /// Wipe existing index first (model swap / repair).
        #[arg(long)]
        force: bool,
        /// Ignore .gitignore/.ignore rules (index everything).
        #[arg(long)]
        no_ignore: bool,
        /// Report what WOULD be embedded (files, chunks, bytes, estimate)
        /// without writing anything: no store, no vectors, no `<root>/egr/`.
        #[arg(long)]
        dry_run: bool,
        /// Chunk size cap in characters (500..=20000, default 2000); must
        /// also fit the token limit — see --max-tokens (the default 2048-token
        /// limit caps this at 2016 chars).
        /// Changing it re-chunks on the next `index` (part of the ceremony
        /// digest since 0.8.0 — no --force needed).
        #[arg(long, value_name = "CHARS")]
        chunk_max_chars: Option<usize>,
        /// Document ceremony for the embedded text: none | file | parent
        /// (default: backend's own default).
        #[arg(long, value_name = "MODE")]
        doc_title: Option<String>,
    },
    /// Hybrid search: BM25 + vector, fused.
    Search {
        /// Natural-language query.
        query: String,
        /// Restrict results to this subpath (resolved against --root).
        #[arg(long)]
        path: Option<String>,
        /// Top-k results (clamped 1..=100).
        #[arg(long, default_value_t = 10)]
        k: usize,
        /// Result detail: paths | snippet | full (default: paths).
        /// `paths` = rank/line range/leg evidence, no body.
        /// `snippet` = + a 160-char match line (one call to judge a hit).
        /// `full` = whole chunk body (≤2000 chars per hit; ~5K tokens at k=10).
        #[arg(long, value_name = "LEVEL", default_value = "paths")]
        detail: String,
        /// DEPRECATED alias for `--detail full`.
        #[arg(long)]
        show: bool,
        /// Max results per distinct file, post-fusion (default 3; 0 disables).
        /// Overflow is backfilled in rank order, so recall never drops — only
        /// ordering changes.
        #[arg(long, value_name = "N", default_value_t = 3)]
        per_file: usize,
        /// Vector (semantic) leg weight in fusion (0..=4, default 1.0).
        #[arg(long, value_name = "W")]
        vector_weight: Option<f32>,
        /// Lexical (BM25) leg weight in fusion (0..=4, default 1.0).
        #[arg(long, value_name = "W")]
        lexical_weight: Option<f32>,
        /// Query instruction prefix for the asymmetric models
        /// (default: backend's own, e.g. "code retrieval").
        #[arg(long, value_name = "TASK")]
        query_task: Option<String>,
    },
    /// One-shot semantic search over a tree that has never been indexed.
    /// No index directory, no persistent state: walk, chunk, rank, print,
    /// exit. For foreign trees you will not query twice.
    Quick {
        /// Natural-language or identifier query.
        query: String,
        /// File or folder to search (explicit paths ignore .gitignore,
        /// same rule as `egr index`).
        path: PathBuf,
        /// Top-k results (clamped 1..=100).
        #[arg(long, default_value_t = 10)]
        k: usize,
        /// Result detail: paths | snippet | full (default; paths). Same
        /// meaning as `egr search --detail`.
        #[arg(long, value_name = "LEVEL", default_value = "paths")]
        detail: String,
        /// Max results per distinct file (default 1; 0 disables). `quick`
        /// DROPS later rows of a repeated path (no backfill) so the top-k is
        /// distinct answers — unlike `search`, which backfills. Raise this to
        /// see several chunks of one file.
        #[arg(long, value_name = "N", default_value_t = 1)]
        per_file: usize,
        /// Static filter + BM25 only, no f2llm rerank (~1.1 s at 2 MB).
        /// Quality ceiling: ranking is potion-cosine, which is noisier
        /// than the rerank — see CLI.md `egr quick`.
        #[arg(long)]
        fast: bool,
        /// Refuse before embedding when the run projects over this many
        /// seconds (default 10). Never subsamples — a recall lie.
        #[arg(long, value_name = "SECONDS", default_value_t = 10.0)]
        budget: f64,
        /// Retained-text ceiling in bytes (default 64MB): refuse before
        /// reading bodies when the tree's text exceeds it. The MEMORY guard —
        /// independent of --budget because time and RAM are different
        /// failure modes. Peak RSS is O(this + model).
        #[arg(long, value_name = "BYTES", default_value_t = egr_core::quick::DEFAULT_MAX_BYTES)]
        max_bytes: u64,
        /// Ignore .gitignore/.ignore rules (search everything).
        #[arg(long)]
        no_ignore: bool,
        /// Rerank slice length in words (default 110). `0` reranks the
        /// WHOLE chunk (no slicing). This changes the text reaching the
        /// embedder — but `quick` persists nothing, so it is not a ceremony
        /// digest input (see ceremony.rs).
        #[arg(long, value_name = "N")]
        rerank_slice_words: Option<i64>,
        /// Cap on the deduped static ∪ BM25 candidate union (default 28;
        /// range 1..=200). Candidate-selection only.
        #[arg(long, value_name = "N")]
        union_cap: Option<usize>,
        /// Static (potion) candidate depth: `auto` (default) routes by query
        /// shape (15 identifier / 25 natural language); an explicit N
        /// overrides both shapes. Candidate-selection only.
        #[arg(long, value_name = "N|auto")]
        static_depth: Option<String>,
        /// BM25 candidate quota: `auto` (default) routes by query shape
        /// (10 identifier / 0 natural language); an explicit N overrides
        /// both. 0 disables the transient FTS build. Candidate-selection only.
        #[arg(long, value_name = "N|auto")]
        bm25_quota: Option<String>,
        /// Stage-2 judge: `hs1` (default; a cross-encoder, measured 36 top-1
        /// vs f2llm's 31) or `embedder` (cosine rollback, warm daemon path).
        /// env EGR_JUDGE.
        #[arg(long, value_name = "NAME")]
        judge: Option<String>,
        /// Window locator: `off` (default), `pick` or `maxsim-rrf`. Both live
        /// modes only REORDER rerank candidates — no embedded text changes, so
        /// neither is a ceremony digest input. `pick` costs no extra judge
        /// pairs; `maxsim-rrf` judges a second text for every LONG chunk, so
        /// its cost is `1 + long/total`. env EGR_LOCATOR.
        #[arg(long, value_name = "MODE")]
        locator: Option<String>,
    },
    /// Index status: paths, chunk counts, model, consistency verdict.
    Status {
        /// List EVERY daemon found in the default socket dirs
        /// (`$XDG_RUNTIME_DIR/egr/` and `/tmp/egr-<uid>/`) with pid, model,
        /// uptime, RSS and requests served — one glance at the whole fleet.
        /// Daemons on an explicit `--socket` outside those dirs are NOT
        /// listed; probe one with a plain `egr status` and `EGR_SOCKET`.
        #[arg(long)]
        fleet: bool,
        /// Staleness report: compare every indexed file's stored (mtime, size)
        /// against the live tree; counts fresh/changed/deleted/unknown. A read
        /// never creates state (constraint 7). See CLI.md.
        #[arg(long)]
        check: bool,
    },
    /// Remove a path (or everything with --all) from the index.
    Drop {
        path: Option<String>,
        #[arg(long)]
        all: bool,
    },
    /// Verify a quoted citation against live bytes: PATH:LINE --quote "…".
    Verify(commands::VerifyArgs),
    /// Run the model daemon: hold one embedding session, serve vectors over a
    /// unix socket (SPEC §2.1, §7.0). Clients auto-spawn it; running this by
    /// hand is for foreground debugging or an explicit long-lived instance.
    Serve {
        /// Detach: spawn a background daemon, wait until it answers `ping`,
        /// print its socket path and exit. Safe to run repeatedly — a second
        /// call reports the existing daemon and exits 0.
        #[arg(long)]
        detach: bool,
        /// Exit after this many seconds with no request (default 300; 0 =
        /// never expire).
        #[arg(long, value_name = "SECONDS", default_value_t = 300)]
        idle: u64,
        /// Ask the running daemon to stop. Not running is a success with a
        /// message, not an error.
        #[arg(long)]
        stop: bool,
        /// With --stop: stop EVERY daemon the fleet scan answers in the
        /// default socket dirs, not just this model's. Mutually exclusive
        /// with --socket (the sweep decides its own targets; --socket pins
        /// the stop to one daemon — exactly one of the two, never both).
        #[arg(long, requires = "stop", conflicts_with = "socket")]
        all: bool,
        /// Explicit socket path, overriding `$XDG_RUNTIME_DIR/egr/` and
        /// `/tmp/egr-<uid>/` (also settable as EGR_SOCKET for clients).
        #[arg(long, value_name = "PATH")]
        socket: Option<PathBuf>,
        /// Do not pre-load the judge at startup. Warming pays the scorer's
        /// load and first forward before any client connects, so the first
        /// `quick` is not 3 s slower than the second; it costs the idle
        /// daemon ~500 MB (ort) or ~455 MB of VRAM (burn).
        #[arg(long)]
        no_warm: bool,
    },
}
