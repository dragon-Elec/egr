//! egr — embedding grep: semantic search for anything text-shaped.
//!
//! Error-handling contract (review 2026-11-09, second-pass finding):
//! every fallible operation either (a) propagates via `?`, or
//! (b) is counted into a named telemetry category that the command
//! reporting line must surface. No `.ok()`, no silenced `.flatten()`,
//! no `let _ =` on Results. Silent successes are spec violations.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

use commands::{
    Detail, cmd_drop, cmd_index, cmd_quick, cmd_search, cmd_status, cmd_status_fleet, default_hint,
    json_str, parse_detail, resolve_judge, resolve_knobs, resolve_locator,
};

#[derive(Parser)]
#[command(
    name = "egr",
    version,
    about = "embedding grep: hybrid BM25+vector semantic search"
)]
struct Cli {
    /// Index root (default: for `index`, the target itself; otherwise the cwd).
    /// Chunks live in <root>/egr/.
    #[arg(long, global = true)]
    root: Option<PathBuf>,

    /// Machine-readable JSON on stdout (agent/MCP paths). Human telemetry
    /// stays on stderr so pipelines can consume stdout safely.
    #[arg(long, global = true)]
    json: bool,

    /// Suppress the `embedder: … (auto: …)` line and other status chatter.
    #[arg(long, global = true)]
    quiet: bool,

    // ---- session-scoped override knobs (SPEC §5 tier 3) ---------------------
    // These set the same variables the probe harness uses, so an ablation is
    // `egr --embedder gemma search …` instead of `EGR_EMBEDDER=gemma egr …`.
    // A flag always wins over the environment. Nothing is persisted: the next
    // invocation without the flag is back to the config default.
    /// Force an embedding backend: stub | gemma | f2llm (default: auto).
    #[arg(long, global = true, value_name = "NAME")]
    embedder: Option<String>,

    /// Which inference runtime executes the forward: ort | burn (default: ort).
    /// `burn` needs a binary built with `--features burn-rt`; asking for it on a
    /// default build is a loud error naming the feature, never a silent
    /// fallback. The runtime is NOT part of the index's model identity: same
    /// weights and ceremony ⇒ same `model_id`, so switching runtimes never
    /// forces a re-index (the ADR-001 §8 gates cover the numerics).
    #[arg(long, global = true, value_name = "RT")]
    infer_runtime: Option<String>,

    /// ONNX intra-op threads (default: half the cores, capped at 8).
    #[arg(long, global = true, value_name = "N")]
    threads: Option<usize>,

    /// Attention-unit budget, batch_rows × max_len² (default 1_000_000).
    /// Lower it to cap peak RAM on long chunks.
    #[arg(long, global = true, value_name = "UNITS")]
    attention_units: Option<usize>,

    /// Per-text token cap (1..=the model's positional ceiling; default 2048).
    /// A text over the cap is REFUSED with the arithmetic, never silently
    /// cut, unless --allow-truncation is given. `EGR_MAX_TOKENS` is the env
    /// form. Raising it is a quadratic RAM/time decision (attention is O(S²));
    /// --attention-units bounds the batch a row is packed into, not one
    /// oversized row.
    #[arg(long, global = true, value_name = "N")]
    max_tokens: Option<usize>,

    /// Opt into lossy embedding: cut a text that exceeds the token cap
    /// instead of refusing, and report how many were cut (`index --json`
    /// grows a "truncated" count). Deliberately has no config-file form: an
    /// escape hatch must not be persistable by accident.
    #[arg(long, global = true)]
    allow_truncation: bool,

    /// Chunk overlap in lines between consecutive chunks (0..=20, default 0).
    /// A phrase straddling a chunk boundary is otherwise invisible to both
    /// chunks. Changing it changes the ceremony digest in the files-table
    /// skip key, so a re-index re-chunks without --force (0.8.0).
    #[arg(long, global = true, value_name = "N")]
    chunk_overlap_lines: Option<usize>,

    /// Run embedding in-process, even when `egr serve` is available.
    /// `EGR_NO_DAEMON=1` is the same request without argv (SPEC §7.0).
    #[arg(long, global = true)]
    no_daemon: bool,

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
    check_burn: Option<String>,

    /// Omitted only by `--check-burn`, which is a whole-process mode rather
    /// than a command over a root.
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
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
        #[arg(long, value_name = "BYTES", default_value_t = crate::quick::DEFAULT_MAX_BYTES)]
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
        /// Compare each indexed file's stored (mtime, size) against the live
        /// tree and report fresh/changed/deleted/unknown counts. A read never
        /// creates state (constraint 7). Refuses (exit 1) when the root is
        /// not indexed or is inaccessible.
        #[arg(long)]
        check: bool,
    },
    /// Remove a path (or everything with --all) from the index.
    Drop {
        path: Option<String>,
        #[arg(long)]
        all: bool,
    },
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
    },
}

fn main() -> Result<()> {
    // `Cli::parse()` exits the process itself on bad argv (clap's behaviour)
    // and its message is plain text. That is fine for a human and hostile to
    // an agent that asked for --json. Detect --json from raw argv first so
    // even an argument error can come back as JSON.
    //
    // NOTE: `main`'s `Result` exit path is exit 1 (anyhow). Every usage-class
    // failure (rejected flag name OR value) goes through `usage_fail` below,
    // which exits 2 — the exit-code taxonomy is not derivable from `main`'s
    // signature alone; the discipline is "never `?` a usage-class check".
    let wants_json = std::env::args().any(|a| a == "--json");
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(e) => {
            if wants_json {
                println!(
                    "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                    json_str(&e.to_string()),
                    json_str("fix the arguments; see `egr --help`")
                );
                std::process::exit(2);
            }
            // Not a --json call: clap's own rendering (help/version/errors).
            e.exit();
        }
    };
    // When --json was requested, errors must ALSO be machine-readable on
    // stdout. An agent that pipes stdout (the normal pattern: `egr … --json
    // 2>/dev/null`) previously got an empty stream plus exit 1, with the
    // reason unreachable — it could only guess. Now it gets
    // {"error": {...}} and can act on `hint`.
    let json_errors = cli.json;
    // --quiet is implemented by setting one env var that `status_line()`
    // checks, so there is a single definition of "quiet" and the MCP layer
    // can get the same behaviour without argv (EGR_QUIET=1).
    if cli.quiet {
        // SAFETY: single-threaded at this point, before any embedder or
        // walker thread exists.
        unsafe { std::env::set_var("EGR_QUIET", "1") };
    }
    if cli.no_daemon {
        // Same pattern as --quiet: one definition of the predicate
        // (`remote::disabled`), reachable from argv and from the environment
        // (`EGR_NO_DAEMON=1`, which the daemon itself must not inherit in a way
        // that blocks its own clients — it does not read this flag at all).
        // SAFETY: single-threaded, before any daemon or worker exists.
        unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
    }
    if cli.allow_truncation {
        // `--max-tokens` rides the Config tiers (file/env/flag); this one
        // deliberately has no config-file form (limits.rs's module doc: an
        // escape hatch must not be persistable by accident). One definition
        // of the predicate, in `limits::allow_truncation`.
        // SAFETY: single-threaded, before any daemon or worker exists.
        unsafe { std::env::set_var(limits::ENV_ALLOW_TRUNCATION, "1") };
    }
    // U2/U3: canonicalize the root ONCE, at the boundary. Every path
    // comparison in the codebase (walk exclusion, --path scope, drop
    // candidates, prune prefix) is form-sensitive; a relative --root produced
    // the "N of N+2" anomaly under `--root .` because `./egr` vs absolute
    // walk paths never matched. One canonicalization kills the class.
    //
    // Root is resolved BEFORE config load because the project config lives at
    // <root>/.egr.toml.
    let root_explicit = cli.root.is_some();
    let cwd = match cli.root.clone() {
        Some(r) => r,
        None => std::env::current_dir()?,
    }
    .canonicalize()
    .with_context(|| {
        format!(
            "--root not accessible: {}",
            cli.root
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(cwd)".into())
        )
    })
    .inspect_err(|e| {
        if json_errors {
            let full = format!("{e:#}");
            println!(
                "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                json_str(&full),
                json_str("check the path exists and is readable")
            );
        }
    })?;

    // ---- three-tier settings resolution (SPEC §5) -------------------------
    // 1. config file (user, then project)  2. environment  3. CLI flags.
    // Everything converges on one `Config` so there is no second system that
    // can drift, and every knob has exactly one precedence rule.
    let mut cfg = match config::Config::load(&cwd) {
        Ok(c) => c,
        Err(e) => {
            if json_errors {
                let full = format!("{e:#}");
                println!(
                    "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                    json_str(&full),
                    json_str("fix the config file (see egr --help / docs)")
                );
            }
            return Err(e);
        }
    };
    // Report where settings came from — a silent config file is a silent lie
    // when a user wonders why a backend changed.
    if !cfg.sources.is_empty() && std::env::var_os("EGR_QUIET").is_none() {
        let list: Vec<String> = cfg
            .sources
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        eprintln!("config: {}", list.join(", "));
    }
    // `cfg.apply()` below overwrites `EGR_EMBEDDER`; `quick` must tell a
    // persisted export from a flag typed at this call.
    let embedder_env_raw = std::env::var("EGR_EMBEDDER").ok();

    // Tier 3 overrides. Collect the first validation failure instead of bailing
    // immediately so it can go through the JSON error path.
    let mut flag_err: Option<anyhow::Error> = None;
    if let Some(v) = &cli.embedder {
        match config::Backend::parse_public(v) {
            Some(b) => cfg.backend = b,
            None => {
                flag_err.get_or_insert_with(|| {
                    anyhow::anyhow!(
                        "--embedder must be one of: {} (got '{v}')",
                        crate::models::registry::cli_names()
                    )
                });
            }
        }
    }
    if let Some(v) = &cli.infer_runtime {
        match infer::RuntimeKind::parse_public(v) {
            Some(k) => cfg.infer_runtime = Some(k),
            None => {
                flag_err.get_or_insert_with(|| {
                    anyhow::anyhow!("--infer-runtime must be ort or burn (got '{v}')")
                });
            }
        }
    }
    if let Some(v) = cli.threads {
        if v == 0 || v > 32 {
            flag_err.get_or_insert_with(|| anyhow::anyhow!("--threads must be 1..=32 (got {v})"));
        } else {
            cfg.threads = Some(v);
        }
    }
    if let Some(v) = cli.attention_units {
        if v < 10_000 {
            flag_err.get_or_insert_with(|| {
                anyhow::anyhow!(
                    "--attention-units must be >= 10000 (got {v}); smaller than one \
                     short chunk and the batcher would loop forever"
                )
            });
        } else {
            cfg.attention_units = Some(v);
        }
    }
    if let Some(v) = cli.max_tokens {
        // Flag-layer bounds only: the backend may still be Auto, so the REAL
        // per-model ceiling is `limits::resolve`'s job once a model is
        // chosen. Validating against the resolved backend here still turns
        // `--embedder f2llm --max-tokens 100000` into a usage error (exit 2)
        // instead of a model-open failure.
        let ceil = match cfg.backend {
            // The stub hashes text: no tokenizer, so no per-model ceiling.
            // `resolve` warns that the variable is inert there rather than
            // refusing a value it cannot judge.
            config::Backend::Stub => limits::CEILING_MAX,
            b => limits::ceiling_for(b.as_str()),
        };
        if v == 0 || v > ceil {
            flag_err.get_or_insert_with(|| {
                anyhow::anyhow!(
                    "--max-tokens must be 1..={ceil} for backend '{}' (got {v}) — the ceiling \
                     is that model's max_position_embeddings, and attention cost grows with \
                     the SQUARE of sequence length",
                    cfg.backend.as_str()
                )
            });
        } else {
            cfg.max_tokens = Some(v);
        }
    }
    if let Some(v) = cli.chunk_overlap_lines {
        if v > 20 {
            flag_err.get_or_insert_with(|| {
                anyhow::anyhow!("--chunk-overlap-lines must be 0..=20 (got {v})")
            });
        } else {
            // Not routed through Config::apply: the knob is chunker-local and
            // read straight from the environment (same pattern as EGR_QUIET).
            // A different overlap value produces different chunks; since 0.8.0
            // it rides in the ceremony digest, so the next `index` re-chunks
            // without --force.
            // SAFETY: single-threaded, before any embedder or walker thread.
            unsafe { std::env::set_var("EGR_CHUNK_OVERLAP_LINES", v.to_string()) };
        }
    }
    match cli.cmd.as_ref() {
        None => {}
        Some(Cmd::Index {
            chunk_max_chars,
            doc_title,
            ..
        }) => {
            if let Some(n) = chunk_max_chars {
                let clamped = (*n).clamp(500, 20_000);
                if clamped != *n {
                    eprintln!("warning: --chunk-max-chars clamped to {clamped}");
                }
                cfg.chunk_max_chars = Some(clamped);
            }
            if let Some(m) = doc_title {
                match config::DocTitle::parse_public(m) {
                    Some(d) => cfg.doc_title = Some(d),
                    None => {
                        flag_err.get_or_insert_with(|| {
                            anyhow::anyhow!("--doc-title must be none, file or parent (got '{m}')")
                        });
                    }
                }
            }
        }
        Some(Cmd::Search {
            vector_weight,
            lexical_weight,
            query_task,
            ..
        }) => {
            if let Some(w) = vector_weight {
                // SPEC §2.6: clamp with a VISIBLE warning. This was a silent
                // clamp before v0.7.1 while the spec promised a warning —
                // a caller tuning fusion had no way to know 9 meant 4.
                let clamped = w.clamp(0.0, 4.0);
                if clamped != *w {
                    eprintln!("warning: --vector-weight clamped {w} -> {clamped}");
                }
                cfg.vector_weight = Some(clamped);
            }
            if let Some(w) = lexical_weight {
                let clamped = w.clamp(0.0, 4.0);
                if clamped != *w {
                    eprintln!("warning: --lexical-weight clamped {w} -> {clamped}");
                }
                cfg.lexical_weight = Some(clamped);
            }
            if let Some(t) = query_task {
                cfg.query_task = Some(t.clone());
            }
        }
        _ => {}
    }
    if let Some(e) = flag_err {
        // A rejected flag VALUE is the same class of mistake as a rejected
        // flag NAME: usage, exit 2 (SPEC §7.4 taxonomy since v0.7.1). These
        // used to fall through to the command-failure exit (1), which
        // misrouted agents that branch on "exit 2 = my invocation was
        // malformed, fix and retry".
        commands::usage_fail(json_errors, &e);
    }
    // SAFETY: single-threaded; no embedder or walker exists yet. The backend
    // modules read their settings from the environment, which keeps them free
    // of a config dependency and testable in isolation.
    unsafe { cfg.apply() };

    // `--check-burn` is a whole-process MODE, not a command over a root: it
    // loads two runtimes in one process, which is the only way to compare them
    // on identical input. Handled before dispatch so no command can run with a
    // half-built index behind it.
    if let Some(mode) = cli.check_burn.as_deref() {
        // SAFETY: single-threaded, before any embedder exists; the daemon must
        // not serve one side of a numerics comparison.
        unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
        return commands::check_burn(mode, cli.json);
    }

    let Some(cmd) = cli.cmd else {
        // No subcommand and no mode: the invocation is malformed. Exit 2 (SPEC
        // §7.4) rather than printing help on the failure path.
        commands::usage_fail(json_errors, &anyhow::anyhow!("a subcommand is required"));
    };

    match cmd {
        Cmd::Index {
            path,
            force,
            no_ignore,
            ..
        } => {
            // Default root for `index` is the TARGET itself, always.
            // "index this folder" means "that folder's index lives in that
            // folder" — the only rule that makes a later
            // `search --root <that folder>` work. Using the cwd made
            // `cd /tmp && egr index /tmp/opencode/rx` write /tmp/egr and
            // then `search --root /tmp/opencode/rx` found nothing.
            let root = if root_explicit {
                cwd
            } else {
                let t = path.canonicalize().unwrap_or_else(|_| path.clone());
                if t.is_dir() {
                    t
                } else {
                    t.parent().map(|p| p.to_path_buf()).unwrap_or(t)
                }
            };
            cmd_index(&root, &path, force, cli.json, no_ignore)
        }
        Cmd::Search {
            query,
            path,
            k,
            detail,
            show,
            per_file,
            ..
        } => {
            // --detail is flag-value validation: reject at dispatch with the
            // usage class (exit 2, SPEC §7.4) instead of letting it flow to
            // the command-failure path (exit 1).
            let level = match parse_detail(&detail) {
                Ok(l) => l,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            // --show is a deprecated alias for --detail full; it wins when
            // both are given (the more explicit ask).
            if show {
                eprintln!(
                    "warning: --show is deprecated; use --detail full (snippet adds a 160-char match line per hit)"
                );
            }
            let level = if show { Detail::Full } else { level };
            cmd_search(&cwd, &query, path.as_deref(), k, level, per_file, cli.json)
        }
        Cmd::Quick {
            query,
            path,
            k,
            detail,
            per_file,
            fast,
            budget,
            max_bytes,
            no_ignore,
            rerank_slice_words,
            union_cap,
            static_depth,
            bm25_quota,
            judge,
            locator,
        } => {
            // Same class of validation as `search`'s flags: a nonpositive
            // --budget or --max-bytes is a malformed invocation, exit 2
            // (SPEC §7.4). cmd_quick keeps its own guards for non-argv
            // callers; this arm is the argv path.
            if budget <= 0.0 {
                commands::usage_fail(
                    json_errors,
                    &anyhow::anyhow!("--budget must be > 0 (got {budget})"),
                );
            }
            if max_bytes == 0 {
                commands::usage_fail(json_errors, &anyhow::anyhow!("--max-bytes must be > 0 (got 0)"));
            }
            let level = match parse_detail(&detail) {
                Ok(l) => l,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            // The four ranking knobs are flag-value validation too: a bad
            // value (negative slice, out-of-range cap, `0` depth, junk) is a
            // malformed invocation, exit 2 (SPEC §7.4) — NOT the
            // command-failure exit 1. Resolved here so `cmd_quick` receives
            // validated values and non-argv callers (tests) get the same
            // guards via the same `resolve_knobs`.
            let (rerank_slice_words, overrides) = match resolve_knobs(
                rerank_slice_words,
                union_cap,
                static_depth,
                bm25_quota,
            ) {
                Ok(v) => v,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            let (judge, judge_explicit) = match resolve_judge(judge.as_deref()) {
                Ok(j) => j,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            let locator = match resolve_locator(locator.as_deref()) {
                Ok(l) => l,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            // See `quick::embedder_scope` for the rule and its evidence.
            quick::embedder_scope::check(
                cli.embedder.as_deref(),
                embedder_env_raw.as_deref(),
                cfg.backend,
                judge,
                judge_explicit,
                fast,
                cli.json,
            );
            cmd_quick(
                &query,
                &path,
                k,
                level,
                per_file,
                fast,
                budget,
                max_bytes,
                no_ignore,
                rerank_slice_words,
                overrides,
                judge,
                judge_explicit,
                locator,
                cli.json,
            )
        }
        Cmd::Status { fleet, check } => {
            if fleet {
                cmd_status_fleet(cli.json)
            } else {
                cmd_status(&cwd, cli.json, check)
            }
        }
        Cmd::Drop { path, all } => cmd_drop(&cwd, path.as_deref(), all, cli.json),
        Cmd::Serve {
            detach,
            idle,
            stop,
            all,
            socket,
        } => {
            // `serve` is the one command that is not about a root: skip root
            // canonicalization errors by not depending on them (already done
            // above, harmlessly). Its exit code is a value, not an error: a
            // second `serve` finding a live daemon is success.
            //
            // NOTE: no bare `?` here. `?` inside a match arm is `return
            // Err(..)` from main, which BYPASSES the `.inspect_err` chained
            // onto this match — the `--json` error envelope is constraint 10
            // ("every failure in --json mode is one JSON object on stdout")
            // and a serve bind failure that skipped it produced exit 1 with
            // EMPTY stdout, the exact worst failure shape the bounce tests
            // exist for. Handle the error inside the arm instead.
            let code = match daemon::run(
                daemon::ServeArgs {
                    detach: detach && !stop,
                    idle_s: idle,
                    stop,
                    stop_all: all,
                    socket: backend::socket_override(socket.as_deref()),
                    json: cli.json,
                },
                cli.quiet,
            ) {
                Ok(code) => code,
                Err(e) => {
                    if json_errors {
                        let full = format!("{e:#}");
                        let class_hint = default_hint(&full);
                        let hint = if class_hint.starts_with("run with --help") {
                            full.rsplit_once(" — ")
                                .map(|(_, h)| h.to_string())
                                .unwrap_or(class_hint)
                        } else {
                            class_hint
                        };
                        println!(
                            "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                            json_str(&full),
                            json_str(&hint)
                        );
                    }
                    return Err(e);
                }
            };
            std::process::exit(code);
        }
    }
    .inspect_err(|e| {
        if json_errors {
            // `{:#}` renders the whole anyhow chain ("a: b: c"), which is
            // what a caller needs; `hint` is the actionable half when the
            // message follows our "… — run `egr index <path>`" convention.
            let full = format!("{e:#}");
            // Prefer the class-based hint: our messages already carry a
            // "— do X" tail, but the class map produces consistent wording
            // across commands (e.g. "pass real search terms" vs the
            // command-specific phrasing).
            let class_hint = default_hint(&full);
            let hint = if class_hint.starts_with("run with --help") {
                full.rsplit_once(" — ")
                    .map(|(_, h)| h.to_string())
                    .unwrap_or(class_hint)
            } else {
                class_hint
            };
            println!(
                "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                json_str(&full),
                json_str(&hint)
            );
        }
    })
}

// module refs
mod artifacts;
mod backend;
mod ceremony;
mod chunker;
mod commands;
mod config;
mod daemon;
mod embedder;
mod f2llm;
mod freshness;
mod infer;
mod judge;
mod limits;
mod models;
mod ortenv;
mod proto;
mod quick;
mod remote;
mod search;
mod snippet;
mod store;
#[cfg(test)]
mod testlock;
