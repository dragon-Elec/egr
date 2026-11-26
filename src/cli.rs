//! The argv surface: `Cli` and the `Cmd` subcommand enum.
//!
//! Split out of `main.rs` when that file reached its 35,840 B cap (AGENTS.md
//! "Hard rules"). The GLOBAL flags moved to `egr_core::flags` on 2026-11-26,
//! because `egr serve` EXECS `egr-gpu` with this argv forwarded verbatim: a flag
//! known to one binary and not the other would fail with clap's `unexpected
//! argument` inside a client's auto-spawn. Every doc comment there IS the
//! `--help` text and moved with its field.
//!
//! `main` still owns dispatch; this module owns only what clap parses.

use clap::{Parser, Subcommand};
use std::path::PathBuf;

use egr_core::commands;
use egr_core::flags::{GlobalFlags, ServeCli};

#[derive(Parser)]
#[command(
    name = "egr",
    version,
    about = "embedding grep: hybrid BM25+vector semantic search"
)]
pub(crate) struct Cli {
    // --root/--json/--quiet/--embedder/--infer-runtime/--threads/
    // --attention-units/--max-tokens/--allow-truncation/--chunk-overlap-lines/
    // --no-daemon/--check-burn, in one definition shared with `egr-gpu`.
    #[command(flatten)]
    pub(crate) flags: GlobalFlags,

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
    ///
    /// The daemon itself is the separate `egr-gpu` binary (it is the only
    /// artifact that links burn); this subcommand EXECS it with the same argv,
    /// so the flags and the behaviour are exactly the daemon's.
    Serve(ServeCli),
}
