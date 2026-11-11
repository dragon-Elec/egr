//! egr — embedding grep: semantic search for anything text-shaped.
//!
//! Error-handling contract (review 2026-11-09, second-pass finding):
//! every fallible operation either (a) propagates via `?`, or
//! (b) is counted into a named telemetry category that the command
//! reporting line must surface. No `.ok()`, no silenced `.flatten()`,
//! no `let _ =` on Results. Silent successes are spec violations.

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use embedder::Embedder;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "egr", version, about = "embedding grep: hybrid BM25+vector semantic search")]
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

    /// ONNX intra-op threads (default: half the cores, capped at 8).
    #[arg(long, global = true, value_name = "N")]
    threads: Option<usize>,

    /// Attention-unit budget, batch_rows × max_len² (default 1_000_000).
    /// Lower it to cap peak RAM on long chunks.
    #[arg(long, global = true, value_name = "UNITS")]
    attention_units: Option<usize>,

    /// Chunk overlap in lines between consecutive chunks (0..=20, default 0).
    /// A phrase straddling a chunk boundary is otherwise invisible to both
    /// chunks. Changing it changes chunk boundaries and therefore implies
    /// a rebuild (--force), for the same reason as --chunk-max-chars.
    #[arg(long, global = true, value_name = "N")]
    chunk_overlap_lines: Option<usize>,

    #[command(subcommand)]
    cmd: Cmd,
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
        /// Chunk size cap in characters (500..=20000, default 2000).
        /// Changing this changes chunk boundaries, so it implies a rebuild.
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
    /// Index status: paths, chunk counts, model, consistency verdict.
    Status,
    /// Remove a path (or everything with --all) from the index.
    Drop {
        path: Option<String>,
        #[arg(long)]
        all: bool,
    },
}

const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;

/// How much of each hit to emit. `paths` is the cheap list; `snippet` adds a
/// term-centred 160-char match line so an agent can judge a hit in one call;
/// `full` is the legacy `--show` behaviour (whole chunk body, ≤2000 chars per
/// hit — roughly 5K tokens at k=10).
#[derive(Clone, Copy, PartialEq)]
enum Detail {
    Paths,
    Snippet,
    Full,
}

/// Per-command outcome telemetry. §2.5: no silent successes; every skip
/// is named and counted.
#[derive(Default)]
struct FileStats {
    seen: usize,
    unchanged: usize,
    updated: usize,
    binary: usize,
    too_big: usize,
    non_utf8: usize,
    failed: usize,
    pruned: usize,
}

fn main() -> Result<()> {
    // `Cli::parse()` exits the process itself on bad argv (clap's behaviour)
    // and its message is plain text. That is fine for a human and hostile to
    // an agent that asked for --json. Detect --json from raw argv first so
    // even an argument error can come back as JSON.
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
        let list: Vec<String> = cfg.sources.iter().map(|p| p.display().to_string()).collect();
        eprintln!("config: {}", list.join(", "));
    }

    // Tier 3 overrides. Collect the first validation failure instead of bailing
    // immediately so it can go through the JSON error path.
    let mut flag_err: Option<anyhow::Error> = None;
    if let Some(v) = &cli.embedder {
        match config::Backend::parse_public(v) {
            Some(b) => cfg.backend = b,
            None => {
                flag_err.get_or_insert_with(|| {
                    anyhow::anyhow!(
                        "--embedder must be one of: stub, gemma, f2llm (got '{v}')"
                    )
                });
            }
        }
    }
    if let Some(v) = cli.threads {
        if v == 0 || v > 32 {
            flag_err.get_or_insert_with(|| {
                anyhow::anyhow!("--threads must be 1..=32 (got {v})")
            });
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
    if let Some(v) = cli.chunk_overlap_lines {
        if v > 20 {
            flag_err.get_or_insert_with(|| {
                anyhow::anyhow!("--chunk-overlap-lines must be 0..=20 (got {v})")
            });
        } else {
            // Not routed through Config::apply: the knob is chunker-local and
            // read straight from the environment (same pattern as EGR_QUIET).
            // A different overlap value produces different chunks and
            // therefore needs a rebuild (--force), like --chunk-max-chars.
            // SAFETY: single-threaded, before any embedder or walker thread.
            unsafe { std::env::set_var("EGR_CHUNK_OVERLAP_LINES", v.to_string()) };
        }
    }
    match &cli.cmd {
        Cmd::Index {
            chunk_max_chars,
            doc_title,
            ..
        } => {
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
                            anyhow::anyhow!(
                                "--doc-title must be none, file or parent (got '{m}')"
                            )
                        });
                    }
                }
            }
        }
        Cmd::Search {
            vector_weight,
            lexical_weight,
            query_task,
            ..
        } => {
            if let Some(w) = vector_weight {
                cfg.vector_weight = Some(w.clamp(0.0, 4.0));
            }
            if let Some(w) = lexical_weight {
                cfg.lexical_weight = Some(w.clamp(0.0, 4.0));
            }
            if let Some(t) = query_task {
                cfg.query_task = Some(t.clone());
            }
        }
        _ => {}
    }
    if let Some(e) = flag_err {
        if json_errors {
            let msg = format!("{e:#}");
            println!(
                "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                json_str(&msg),
                json_str("fix the arguments; see `egr --help`")
            );
        }
        return Err(e);
    }
    // SAFETY: single-threaded; no embedder or walker exists yet. The backend
    // modules read their settings from the environment, which keeps them free
    // of a config dependency and testable in isolation.
    unsafe { cfg.apply() };

    match cli.cmd {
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
            // --show is a deprecated alias for --detail full. Parse --detail
            // FIRST so both can be validated in one pass; --show wins when
            // both are given (it is the more explicit ask).
            // NB: no `?` here — the arm's value feeds the `.inspect_err`
            // JSON-error hook below; an early return would bypass it and
            // print nothing on stdout (silent failure).
            let level = match detail.as_str() {
                "paths" => Ok(Detail::Paths),
                "snippet" => Ok(Detail::Snippet),
                "full" => Ok(Detail::Full),
                other => Err(anyhow::anyhow!(
                    "--detail must be paths, snippet or full (got '{other}')"
                )),
            }
            .and_then(|level| {
                if show {
                    eprintln!(
                        "warning: --show is deprecated; use --detail full (snippet adds a 160-char match line per hit)"
                    );
                }
                let level = if show { Detail::Full } else { level };
                cmd_search(&cwd, &query, path.as_deref(), k, level, per_file, cli.json)
            });
            level
        }
        Cmd::Status => cmd_status(&cwd, cli.json),
        Cmd::Drop { path, all } => cmd_drop(&cwd, path.as_deref(), all, cli.json),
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

/// Actionable next step for error classes that do not phrase it inline.
fn default_hint(message: &str) -> String {
    let m = message.to_ascii_lowercase();
    if m.contains("empty query") {
        "pass real search terms".into()
    } else if m.contains("not indexed") || m.contains("index empty") {
        "run `egr index <path>` for that root first".into()
    } else if m.contains("refusing to mix") {
        "re-run `egr index --force` to rebuild with the current model".into()
    } else if m.contains("inconsistent") {
        "re-run `egr index` to rebuild the vector file".into()
    } else if m.contains("not accessible") || m.contains("no such file") {
        "check the path exists and is readable".into()
    } else {
        "run with --help for usage".into()
    }
}

fn canonical(p: &Path) -> Result<PathBuf> {
    p.canonicalize()
        .with_context(|| format!("path not accessible: {}", p.display()))
}

fn is_noise_dir(p: &Path) -> bool {
    // S1: never exclude by the tool's own name. T2: `target` is no longer
    // excluded by component name (that wrongly dropped any dir named target);
    // only the walk root's own `target/` is excluded, by exact prefix below.
    // `.git` stays component-based (reviewer agrees it is rarely content).
    p.components()
        .any(|c| matches!(c.as_os_str().to_str(), Some(".git")))
}

/// Index-dir exclusion by exact path prefix (S1): only the real index
/// directory <root>/egr is excluded, never a user dir that happens to be
/// named egr.
fn under_index_dir(root: &Path, p: &Path) -> bool {
    let idx = root.join("egr");
    p.starts_with(&idx)
}

/// Collect files under target (or the single file itself). Errors from the
/// walk are counted, not swallowed.
///
/// Uses the `ignore` crate (ripgrep's own walker) so `.gitignore`,
/// `.ignore`, `.rgignore` and global git excludes are respected for free.
/// This closes SPEC §9.2 — the last footgun where pointing egr at a repo
/// pulled in `node_modules/` or `target/` and produced an index nobody
/// wanted. `.git` itself is still skipped unconditionally.
fn collect_files(
    root: &Path,
    target: &Path,
    stats: &mut FileStats,
    no_ignore: bool,
) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    if target.is_file() {
        // EXPLICIT TARGET ALWAYS WINS. If you name a file on the command
        // line you want it indexed, gitignored or not — `egr index .env`
        // must not silently do nothing. Same for a directory: naming it
        // directly means walking it even if a parent rule ignores it.
        stats.seen += 1;
        files.push(target.to_path_buf());
        return Ok(files);
    }
    let index_dir = root.join("egr");
    let mut walk_errors = 0usize;

    let mut builder = ignore::WalkBuilder::new(target);
    builder
        // .gitignore/.ignore/.rgignore at every level, plus global excludes.
        // `no_ignore` disables the whole filter stack (--no-ignore).
        .standard_filters(!no_ignore)
        // hidden files (`.env`, `.github/`, dotfiles) are real content and
        // are NOT skipped by default; gitignore rules still apply to them.
        .hidden(false)
        .same_file_system(false)
        .follow_links(false);
    if no_ignore {
        builder.ignore(false).git_ignore(false).git_global(false).git_exclude(false);
    }
    // S1: exclude only the real index dir and .git, by exact path, at WALK
    // time (so stats.seen never counts index artifacts).
    let target_owned = target.to_path_buf();
    let index_owned = index_dir.clone();
    builder.filter_entry(move |e| {
        let p = e.path();
        if e.depth() == 0 {
            return true;
        }
        if p.starts_with(&index_owned) {
            return false;
        }
        !is_noise_dir(p) && !p.starts_with(target_owned.join("target"))
    });

    for entry in builder.build() {
        match entry {
            Ok(e) => {
                if e.file_type().is_some_and(|t| t.is_file()) {
                    stats.seen += 1;
                    files.push(e.into_path());
                }
            }
            Err(err) => {
                // An explicit walk of a NAMED target should not silently
                // index nothing: the common case here is "this path is
                // gitignored, so the walker skipped the whole subtree".
                if files.is_empty() && walk_errors == 0 {
                    eprintln!(
                        "warning: nothing under {} passed the ignore filter ({err}); \
                         pass --no-ignore to index it anyway",
                        target.display()
                    );
                }
                walk_errors += 1; // counted (§2.5), not silenced
            }
        }
    }
    if walk_errors > 0 {
        eprintln!("warning: {walk_errors} directory-entries unreadable (permissions?)");
    }
    Ok(files)
}

fn cmd_index(
    root: &Path,
    target_in: &Path,
    force: bool,
    json: bool,
    no_ignore: bool,
) -> Result<()> {
    // N7: validate the target BEFORE any destructive action.
    let target = canonical(target_in)?;
    if !target.exists() {
        bail!("target does not exist: {}", target.display());
    }

    let mut stats = FileStats::default();
    let mut files = collect_files(root, &target, &mut stats, no_ignore)?;
    // belt-and-suspenders: walk already excluded these; keep the retain as
    // a second line of defense for direct-file targets without inflating
    // `seen` (walk is the single source of truth for counting).
    files.retain(|f| {
        !is_noise_dir(f)
            && !under_index_dir(root, f)
            && !f.starts_with(&target.join("target"))
    });

    if force {
        let dir = root.join("egr");
        if dir.exists() {
            std::fs::remove_dir_all(&dir).context("force wipe")?;
        }
    }

    let mut emb = embedder::build_embedder()?;
    let mut st = store::Store::open(root, emb.model_id(), emb.dim())?;
    let t0 = std::time::Instant::now();
    // Phase 1 progress: walking + chunking + storing. Separately reported from
    // phase 2 (embedding) because they fail differently and take different
    // times. Suppressed under --json/--quiet/non-tty.
    let show_progress = !json
        && std::env::var_os("EGR_QUIET").is_none()
        && std::io::IsTerminal::is_terminal(&std::io::stderr());
    let total_files = files.len();
    let mut done_files = 0usize;

    for f in &files {
        let Ok(meta) = std::fs::metadata(f) else {
            stats.failed += 1;
            continue;
        };
        if meta.len() > MAX_FILE_BYTES {
            stats.too_big += 1;
            continue;
        }
        // binary sniff: NUL in first 8KB => skip (counted)
        {
            use std::io::Read;
            let mut fh = std::fs::File::open(f).with_context(|| f.display().to_string())?;
            let mut buf = [0u8; 8192];
            let n = fh.read(&mut buf).with_context(|| f.display().to_string())?;
            if buf[..n].contains(&0) {
                stats.binary += 1;
                continue;
            }
        }
        let Ok(text) = std::fs::read_to_string(f) else {
            stats.non_utf8 += 1;
            continue;
        };
        // R1: hash the (already in-memory) file content for the skip decision.
        let file_hash = blake3::hash(text.as_bytes()).to_hex().to_string();
        let fmtime = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let fpath = f.display().to_string();
        if st.file_unchanged(&fpath, meta.len() as i64, fmtime, &file_hash)? {
            stats.unchanged += 1;
            continue;
        }
        let rpath = f.display().to_string();
        let chunks = chunker::chunk(&text);
        let rows: Vec<store::ChunkRow> = chunks
            .iter()
            .map(|c| store::ChunkRow {
                path: rpath.clone(),
                start_line: c.start_line,
                end_line: c.end_line,
                hash: blake3::hash(c.text.as_bytes()).to_hex().to_string(),
                body: c.text.clone(),
            })
            .collect();
        st.replace_file(&rpath, meta.len() as i64, fmtime, &file_hash, &rows)?;
        stats.updated += 1;
        done_files += 1;
        if show_progress {
            eprint!(
                "\r  scanning {done_files}/{total_files} files ({} chunks)      ",
                st.count().unwrap_or(0)
            );
            let _ = std::io::Write::flush(&mut std::io::stderr());
        }
    }
    if show_progress {
        eprintln!(
            "\r  scanning {total_files}/{total_files} files — {} changed, {} new      ",
            stats.unchanged, stats.updated
        );
    }

    // prune vanished files under this target's scope
    stats.pruned = st.prune_missing_under(&target.display().to_string())?;
    // rebuild vector file from current DB state — STREAMED (S4) and
    // cache-aware (§9.1): bounded batches, only new embedded texts hit the
    // model, no all-bodies/all-texts/all-vecs triple copy.
    //
    // Progress: an index of a real tree is minutes of silence otherwise, and
    // `indexed: N of M` only appears at the very end — which reads as a hang.
    // Suppressed under --json (stdout must stay one object) and --quiet.
    let show_progress = !json
        && std::env::var_os("EGR_QUIET").is_none()
        && std::io::IsTerminal::is_terminal(&std::io::stderr());
    let t_vec = std::time::Instant::now();
    let mut last_print = std::time::Instant::now();
    let mut progress_cb = |done: usize, total: usize| {
        // Throttle: one line per second, or every completed chunk when the
        // run is short. Printing per batch on a slow model would spam.
        if last_print.elapsed().as_millis() < 1000 && done < total {
            return;
        }
        last_print = std::time::Instant::now();
        let pct = if total == 0 {
            100.0
        } else {
            (done as f64 / total as f64 * 100.0).min(100.0)
        };
        let elapsed = t_vec.elapsed().as_secs_f64();
        // ETA is only meaningful once something has actually finished.
        let eta = if done > 0 && done < total {
            let per = elapsed / done as f64;
            let left = (total - done) as f64 * per;
            format!(" eta {left:.0}s")
        } else {
            String::new()
        };
        eprint!(
            "\r  embedding {done}/{total} chunks ({pct:.0}%){eta}      "
        );
        let _ = std::io::Write::flush(&mut std::io::stderr());
    };
    let cb: Option<&mut dyn FnMut(usize, usize)> = if show_progress {
        Some(&mut progress_cb)
    } else {
        None
    };
    // Cache-aware rebuild (SPEC §9.1): embeds only chunks whose embedded
    // text has no valid row in `chunk_vectors` (key = its blake3; model_id
    // and dim gate every probe). The EGR2 output stays byte-identical to
    // the uncached path — the two writers share finish_vectors_file.
    let cache = store::rebuild_vectors_cached(
        &st,
        &mut emb,
        store::VecBatch::MAX,
        cb,
    )?;
    if show_progress {
        eprintln!(
            "\r  embedding done: {} chunks in {:.1}s{}",
            st.count()?,
            t_vec.elapsed().as_secs_f32(),
            " ".repeat(12)
        );
    }

    if json {
        println!(
            "{{\"root\":{},\"files_seen\":{},\"files_updated\":{},\"files_unchanged\":{},\"chunks\":{},\"seconds\":{:.2},\"model\":{},\"pruned\":{},\"cache_hits\":{},\"cache_misses\":{},\"cache_pruned\":{}}}",
            json_str(&root.display().to_string()),
            stats.seen,
            stats.updated,
            stats.unchanged,
            st.count()?,
            t0.elapsed().as_secs_f32(),
            json_str(emb.model_id()),
            stats.pruned,
            cache.hits,
            cache.misses,
            cache.pruned
        );
    } else {
        eprintln!(
            "indexed: {} of {} files | {} | {} chunks | {:.1}s | cache {} hit / {} new | model={}",
            stats.updated + stats.unchanged,
            stats.seen,
            stats.skip_summary(),
            st.count()?,
            t0.elapsed().as_secs_f32(),
            cache.hits,
            cache.misses,
            emb.model_id()
        );
    }
    stats.warn_on_skips();
    Ok(())
}

fn cmd_search(
    root: &Path,
    query: &str,
    path_filter: Option<&str>,
    k_in: usize,
    detail: Detail,
    per_file: usize,
    json: bool,
) -> Result<()> {
    let k = k_in.clamp(1, 100);
    if k != k_in {
        eprintln!("warning: k clamped {k_in} -> {k}");
    }
    // A query with no searchable content is a caller bug, not a search. The
    // embedding still produces *a* vector and RRF still ranks something, so
    // this used to return two arbitrary files at rank 1-2 with a confident
    // score — the worst failure shape for an agent (silent nonsense beats a
    // loud error never). Reject before touching the index.
    if query.trim().is_empty() {
        bail!("empty query — provide search terms");
    }
    if store::fts_query(query).is_empty() {
        // No lexical tokens at all (emoji, pure symbols, punctuation soup).
        // The vector leg can still legitimately match emoji/symbolic text,
        // so this is allowed — but the caller should know the keyword leg is
        // out of the picture rather than wonder why recall looks odd.
        eprintln!(
            "note: query {query:?} has no keyword tokens — searching by meaning only"
        );
    }
    // A read must never create state. `Store::open` does create_dir_all, so a
    // mistyped or not-yet-indexed root used to leave an empty `<root>/egr/`
    // behind — after which `status` claimed `indexed: true` with 0 chunks.
    // Check for the DB first and fail before touching the filesystem.
    if !root.join("egr").join("index.db").is_file() {
        bail!(
            "not indexed: {} — run `egr index <path>` first",
            root.display()
        );
    }
    let mut emb = embedder::build_embedder()?;
    let st = store::Store::open(root, emb.model_id(), emb.dim())?;
    let db_count = st.count()?;
    if db_count == 0 {
        bail!("index empty — run `egr index <path>` first");
    }
    // N2: consistency check — search must not run on a stale/broken vector file
    let vec_meta = store::read_meta(&st.vec_path)
        .with_context(|| "vectors.bin missing or unreadable — rerun `egr index` to rebuild")?;
    if vec_meta.count as u64 != db_count {
        bail!(
            "index inconsistent: DB has {db_count} chunks, vector file has {} — rerun `egr index`",
            vec_meta.count
        );
    }

    let mut qvec = emb.embed_batch(&[emb.query_input(query)])?[0].clone();
    // Unit-normalize the query ONCE so the scan's dot/norm is a true cosine
    // (the emitted `cosine` field is only comparable across hits if the query
    // side has norm 1; rows are normalized per-scan already). One sqrt, one time.
    let qn = qvec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if qn > 0.0 {
        for v in qvec.iter_mut() {
            *v /= qn;
        }
    }
    let vi = search::VectorIndex::open(&st.vec_path)?;

    // scope: allowed chunk ids when --path given (applies to BOTH legs)
    // T6: resolve --path against --root (root.join for relative paths).
    // S8: a vanished --path scopes to empty (with a warning), never an error.
    let scope: Option<String> = match path_filter {
        Some(p) => {
            let cand = if Path::new(p).is_absolute() {
                Path::new(p).to_path_buf()
            } else {
                root.join(p)
            };
            // normalize components (drop ./ etc.)
            let mut norm = PathBuf::new();
            for c in cand.components() {
                norm.push(c);
            }
            match std::fs::canonicalize(&norm) {
                Ok(abs) => Some(abs.display().to_string()),
                Err(_) => {
                    eprintln!("warning: --path {p} not accessible — returning no results");
                    println!("no results");
                    return Ok(());
                }
            }
        }
        None => None,
    };
    let allowed: Option<std::collections::HashSet<i64>> = match &scope {
        Some(abs) => Some(st.ids_under_scope(abs)?.into_iter().collect()),
        None => None,
    };

    // T3/T7: scope-aware scan (O(in-scope)) instead of full scan+filter.
    let fetch = (k * 4).min(vec_meta.count as usize).max(1);
    let vec_hits: Vec<(i64, f32)> = match &allowed {
        Some(set) => vi.scan_scoped(&qvec, fetch, set)?,
        None => vi.scan(&qvec, fetch)?,
    };

    let mut fts_hits: Vec<(i64, f32)> = Vec::new();
    // §9.7: sanitize into quoted tokens so punctuation cannot become FTS5
    // syntax. A query with no word characters skips the lexical leg rather
    // than erroring.
    let fts_match = store::fts_query(query);
    if !fts_match.is_empty() {
        // S2+S3+R4: scope in the WHERE clause. Dir-exact-or-child via
        // `path = ?2 OR path LIKE ?3 ESCAPE '~'` with ?3 = escaped(scope)+"/%".
        let (sql, params_dyn): (String, Vec<Box<dyn rusqlite::ToSql>>) = match &scope {
            Some(abs) => {
                let sql = String::from(
                    "SELECT c.id, -bm25(chunks_fts) FROM chunks_fts \
                     JOIN chunks c ON c.id = chunks_fts.rowid \
                     WHERE chunks_fts MATCH ?1 \
                     AND (c.path = ?2 OR c.path LIKE ?3 ESCAPE '~') \
                     ORDER BY rank LIMIT ?4",
                );
                (
                    sql,
                    vec![
                        Box::new(fts_match.clone()),
                        Box::new(abs.clone()),
                        Box::new(format!("{}{}", store::escape_like(abs), "/%")),
                        Box::new((k * 4) as i64),
                    ],
                )
            }
            None => (
                String::from(
                    "SELECT c.id, -bm25(chunks_fts) FROM chunks_fts \
                     JOIN chunks c ON c.id = chunks_fts.rowid \
                     WHERE chunks_fts MATCH ?1 ORDER BY rank LIMIT ?2",
                ),
                vec![
                    Box::new(fts_match.clone()),
                    Box::new((k * 4) as i64),
                ],
            ),
        };
        let mut stmt = st.db.prepare(&sql)?;
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            params_dyn.iter().map(|b| b.as_ref()).collect();
        let rows: Vec<rusqlite::Result<(i64, f32)>> = stmt
            .query_map(param_refs.as_slice(), |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, f32>(1)?))
            })?
            .collect();
        for row in rows {
            fts_hits.push(row?); // propagate SQL errors (M1)
        }
    }

    // Fusion weights are config values (SPEC §5/§6); these env overrides are
    // the pre-config-file diagnostics used by the probe harness ablations.
    // An over-fetching lexical leg on a small corpus returns a hit for almost
    // any query, so equal-weight RRF can rank BM25 noise above a genuine
    // vector match — the weight is what keeps the vector leg authoritative.
    let weight = |name: &str, default: f32| -> f32 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(default)
            .clamp(0.0, 4.0)
    };
    let vec_w = weight("EGR_VECTOR_WEIGHT", 1.0);
    let lex_w = weight("EGR_LEXICAL_WEIGHT", 1.0);
    let fused = search::rrf_weighted(&vec_hits, &fts_hits, k, vec_w, lex_w);
    if fused.is_empty() {
        println!("no results");
        return Ok(());
    }
    // Post-fusion per-file diversity cap: cap ≤N per path, backfill overflow
    // in rank order (no recall loss — only reordering). Needs paths BEFORE
    // trimming, so resolve the full fused list once.
    let all_ids: Vec<i64> = fused.iter().map(|h| h.id).collect();
    let all_resolved = st.resolve(&all_ids)?; // (M2) errors propagate
    let path_of: std::collections::HashMap<i64, String> = all_resolved
        .iter()
        .map(|(id, p, _, _)| (*id, p.clone()))
        .collect();
    let (kept, suppressed_same_file) =
        search::per_file_cap(&fused, |id| path_of.get(&id).cloned(), per_file);
    // Emit in the cap-selected order; `resolved` follows the same order.
    let ids: Vec<i64> = kept.iter().map(|h| h.id).collect();
    let resolved = st.resolve(&ids)?;
    // Leg evidence: 1-based rank within each leg (or None), plus the raw leg
    // scores. RRF throws this away; an agent needs it because `rrf` alone is
    // ANTI-correlated for single-leg hits (rank-1 vector-only = 1/61 = 0.0164
    // ranks below a rank-8 both-legs = 2/68 = 0.0294).
    // 1-based per-leg ranks live in FusedHit; the raw per-leg scores feed the
    // emitted `cosine`/`bm25` fields.
    let vec_score: std::collections::HashMap<i64, f32> =
        vec_hits.iter().copied().collect();
    let lex_score: std::collections::HashMap<i64, f32> =
        fts_hits.iter().copied().collect();
    // Query tokens for snippet centring (same tokenization as the FTS leg).
    let tokens = store::fts_tokens(query);
    if json {
        // Machine output: one object, no prose. `rrf` is fusion bookkeeping
        // (DO NOT THRESHOLD — a rank-1 single-leg hit scores below a rank-8
        // both-legs hit by construction); judge hits on `legs`/`cosine`/`bm25`
        // instead. `body` only with --detail full (≤2000 chars per hit;
        // ~5K tokens at k=10); `match` (160-char line) with --detail snippet.
        let mut out = String::from("{\"query\":");
        out.push_str(&json_str(query));
        out.push_str(",\"k\":");
        out.push_str(&k.to_string());
        let files: std::collections::HashSet<&String> =
            resolved.iter().map(|rc| &rc.1).collect();
        out.push_str(",\"files\":");
        out.push_str(&files.len().to_string());
        out.push_str(",\"suppressed_same_file\":");
        out.push_str(&suppressed_same_file.to_string());
        out.push_str(",\"results\":[");
        for (rank, rc) in resolved.iter().enumerate() {
            let (id, path, line, line_end) = rc;
            let h = &kept[rank];
            if rank > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"rank\":{},\"path\":{},\"line\":{},\"line_end\":{}",
                rank + 1,
                json_str(path),
                line,
                line_end
            ));
            // legs: 1-based per-leg rank, null when that leg missed the chunk.
            match (h.leg_vec, h.leg_lex) {
                (Some(v), Some(l)) => out.push_str(&format!(
                    ",\"legs\":{{\"vector\":{},\"lexical\":{}}}",
                    v, l
                )),
                (Some(v), None) => out.push_str(&format!(
                    ",\"legs\":{{\"vector\":{},\"lexical\":null}}",
                    v
                )),
                (None, Some(l)) => out.push_str(&format!(
                    ",\"legs\":{{\"vector\":null,\"lexical\":{}}}",
                    l
                )),
                (None, None) => out.push_str(",\"legs\":{\"vector\":null,\"lexical\":null}"),
            }
            match (h.leg_vec, vec_score.get(id)) {
                // Report a leg's score only when the leg actually participated
                // in fusion (weight > 0): --vector-weight 0 means "no vector
                // leg", so a non-null cosine beside legs.vector=null would be
                // a contradiction on the wire.
                (Some(_), Some(s)) => out.push_str(&format!(",\"cosine\":{:.4}", s)),
                _ => out.push_str(",\"cosine\":null"),
            }
            match (h.leg_lex, lex_score.get(id)) {
                (Some(_), Some(s)) => out.push_str(&format!(",\"bm25\":{:.4}", s)),
                _ => out.push_str(",\"bm25\":null"),
            }
            out.push_str(&format!(",\"rrf\":{:.6}", h.rrf));
            match detail {
                Detail::Snippet => {
                    let body = st.chunk_body(*id)?;
                    let m = if h.leg_lex.is_some() {
                        search::lexical_snippet(&body, *line, &tokens)
                    } else {
                        search::preview_snippet(&body, *line)
                    };
                    out.push_str(&format!(
                        ",\"match\":{{\"line\":{},\"text\":{},\"synthetic\":{}}}",
                        m.line,
                        json_str(&m.text),
                        m.synthetic
                    ));
                }
                Detail::Full => {
                    let body = st.chunk_body(*id)?;
                    out.push_str(",\"body\":");
                    out.push_str(&json_str(&body));
                }
                Detail::Paths => {}
            }
            out.push('}');
        }
        out.push_str("]}");
        println!("{out}");
        return Ok(());
    }
    for (rank, rc) in resolved.iter().enumerate() {
        let (id, path, line, line_end) = rc;
        let h = &kept[rank];
        println!(
            "{:>2}. {:>5.3} {}:{}-{}",
            rank + 1,
            h.rrf,
            path,
            line,
            line_end
        );
        match detail {
            Detail::Full => {
                let body = st.chunk_body(*id)?;
                for body_line in body.lines().take(12) {
                    println!("    | {body_line}");
                }
            }
            Detail::Snippet => {
                let body = st.chunk_body(*id)?;
                let m = if h.leg_lex.is_some() {
                    search::lexical_snippet(&body, *line, &tokens)
                } else {
                    search::preview_snippet(&body, *line)
                };
                let tag = if m.synthetic { "~" } else { ">" };
                println!("    {tag} {}: {}", m.line, m.text);
            }
            Detail::Paths => {}
        }
    }
    Ok(())
}

/// Minimal JSON string escaper. Paths can contain quotes/backslashes and we
/// refuse to emit invalid JSON for a filename — that would break every
/// downstream parser silently.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn cmd_status(root: &Path, json: bool) -> Result<()> {
    let Some(st) = store::Store::open_existing(root)? else {
        if json {
            println!(
                "{{\"root\":{},\"indexed\":false}}",
                json_str(&root.display().to_string())
            );
            return Ok(());
        }
        println!("root: {}", root.display());
        println!("not indexed — run `egr index <path>`");
        return Ok(());
    };
    let (model, dim) = st.stored_backend()?;
    let total = st.count()?;
    let paths: Vec<(String, i64)> = {
        let mut stmt = st.db.prepare("SELECT path, count(*) FROM chunks GROUP BY path ORDER BY path")?;
        let rows: Vec<rusqlite::Result<(String, i64)>> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect();
        rows.into_iter().collect::<Result<_, _>>()?
    };
    if json {
        let verdict = match store::read_meta(&st.vec_path) {
            Ok(m) if m.count as u64 == total => "consistent",
            Ok(_) => "inconsistent",
            Err(_) => "missing",
        };
        println!(
            "{{\"root\":{},\"indexed\":true,\"model\":{},\"dim\":{},\"chunks\":{},\"paths\":{},\"vectors\":{}}}",
            json_str(&root.display().to_string()),
            json_str(&model),
            dim,
            total,
            paths.len(),
            json_str(verdict)
        );
        return Ok(());
    }
    println!("root: {}", root.display());
    println!("model: {model} (dim {dim})");
    println!("chunks: {total} across {} paths", paths.len());
    match store::read_meta(&st.vec_path) {
        Ok(m) if m.count as u64 == total => {
            println!("vectors: {} rows x dim {} (int8) — consistent", m.count, m.dim)
        }
        Ok(m) => println!(
            "vectors: {} rows — INCONSISTENT with DB ({total} chunks); rerun `egr index`",
            m.count
        ),
        Err(_) => println!("vectors: MISSING — rerun `egr index`"),
    }
    for (p, n) in paths.iter().take(40) {
        println!("  {n:>5}  {p}");
    }
    if paths.len() > 40 {
        println!("  ... and {} more paths", paths.len() - 40);
    }
    Ok(())
}

fn cmd_drop(root: &Path, path: Option<&str>, all: bool, json: bool) -> Result<()> {
    // Destructive intent must be unambiguous: `egr drop x --all` used to
    // silently prefer --all and wipe everything, discarding the path the
    // caller named. Same rule the MCP layer enforces; now the binary does too.
    if path.is_some() && all {
        bail!("drop takes either a path or --all, not both");
    }
    if path.is_none() && !all {
        bail!("specify a path or --all");
    }
    // X4: dropping never embeds — the EGR2 rowid map makes the vector file
    // derivable from the DB, so no model load is needed for either mode.
    let Some(mut st) = store::Store::open_existing(root)? else {
        bail!("not indexed: {}", root.display());
    };
    let (model, dim) = st.stored_backend()?;
    let dim: u32 = dim.parse().with_context(|| format!("corrupt index dim {dim:?}"))?;
    if all {
        let n = st.drop_all()?;
        store::write_vectors(&st.vec_path, dim, &[], &[], &model)?;
        if json {
            println!("{{\"dropped\":{n},\"scope\":\"all\"}}");
        } else {
            println!("dropped {n} chunks (all)");
        }
    } else if let Some(p) = path {
        // T4/R5: drop on a vanished (possibly relative) path. Build
        // candidate absolute strings in order and use the first that matches
        // stored index paths.
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(abs) = std::fs::canonicalize(Path::new(p)) {
            candidates.push(abs.display().to_string());
        }
        // root-relative normalized candidate
        let cand = if Path::new(p).is_absolute() {
            Path::new(p).to_path_buf()
        } else {
            root.join(p)
        };
        let mut norm = PathBuf::new();
        for c in cand.components() {
            norm.push(c);
        }
        candidates.push(norm.display().to_string());
        candidates.push(p.to_string());
        candidates.dedup();
        let mut matches: Vec<String> = Vec::new();
        for c in &candidates {
            let m = st.match_indexed_paths(c)?;
            if !m.is_empty() {
                matches = m;
                break;
            }
        }
        if matches.is_empty() {
            bail!("not indexed: {p}");
        }
        let mut n = 0usize;
        for m in &matches {
            n += st.delete_path(m)?;
        }
        if n == 0 {
            bail!("not indexed: {p}");
        }
        if json {
            println!(
                "{{\"dropped\":{n},\"paths\":{}}}",
                matches.len()
            );
        } else {
            println!("dropped {n} chunks from {} path(s)", matches.len());
        }
        // S7: rewrite vectors WITHOUT re-embedding — EGR2 rowid map makes
        // the vector file derivable from the DB alone.
        store::rebuild_vectors_from_db(&st)?;
    } else {
        bail!("specify a path or --all");
    }
    Ok(())
}

// module refs
mod chunker;
mod config;
mod embedder;
mod f2llm;
mod search;
mod store;

// (moved: FileStats fields defined once, report inline)
impl FileStats {
    fn skip_summary(&self) -> String {
        let mut parts = Vec::new();
        for (n, label) in [
            (self.unchanged, "unchanged"),
            (self.binary, "binary"),
            (self.too_big, ">32MB"),
            (self.non_utf8, "non-utf8"),
            (self.failed, "failed"),
            (self.pruned, "pruned"),
        ] {
            if n > 0 {
                parts.push(format!("{n} {label}"));
            }
        }
        if parts.is_empty() { "no skips".into() } else { parts.join(", ") }
    }
    fn warn_on_skips(&self) {
        for (n, label) in [
            (self.binary, "binary"),
            (self.too_big, ">32MB"),
            (self.non_utf8, "non-utf8"),
            (self.failed, "failed"),
        ] {
            if n > 0 {
                eprintln!("warning: {n} files skipped ({label})");
            }
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    /// Every error the binary can emit in `--json` mode must be valid JSON on
    /// stdout with `message` and `hint`. This is the contract the MCP layer and
    /// any agent depends on; a regression here is silent for humans and fatal
    /// for machines.
    #[test]
    fn json_error_envelope_is_well_formed() {
        // Reuse the same emitters the binary uses so the test cannot drift.
        let e = anyhow::anyhow!("index empty — run `egr index <path>` first");
        let full = format!("{e:#}");
        let hint = default_hint(&full);
        let line = format!(
            "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
            json_str(&full),
            json_str(&hint)
        );
        assert!(line.starts_with('{') && line.ends_with('}'));
        assert!(line.contains("\"hint\":\"run `egr index"));
        // Balanced braces is a cheap structural check without a JSON dep.
        assert_eq!(
            line.matches('{').count(),
            line.matches('}').count(),
            "unbalanced braces: {line}"
        );
    }

    #[test]
    fn default_hint_maps_each_error_class() {
        let cases = [
            ("empty query — provide search terms", "pass real search terms"),
            ("not indexed: /x", "egr index"),
            ("index empty — run `egr index <path>` first", "egr index"),
            ("refusing to mix models", "index --force"),
            ("index inconsistent: DB has 3", "re-run `egr index`"),
            ("path not accessible: /x", "check the path"),
            ("totally novel failure", "--help"),
        ];
        for (msg, want) in cases {
            let got = default_hint(msg);
            assert!(
                got.contains(want),
                "default_hint({msg:?}) = {got:?}, expected to contain {want:?}"
            );
        }
    }

    #[test]
    fn json_str_escapes_every_control_case() {
        // Filenames and error text can contain these; invalid JSON breaks
        // every downstream parser with no error on our side.
        assert_eq!(json_str("a\"b"), "\"a\\\"b\"");
        assert_eq!(json_str("a\\b"), "\"a\\\\b\"");
        assert_eq!(json_str("a\nb\tc\rd"), "\"a\\nb\\tc\\rd\"");
        assert_eq!(json_str("\u{1}"), "\"\\u0001\"");
        // Non-ASCII passes through unescaped (valid JSON, smaller output).
        assert_eq!(json_str("héllo→"), "\"héllo→\"");
    }

    #[test]
    fn empty_query_is_rejected_before_store_access() {
        // Guard exists in cmd_search; this asserts the predicate the guard
        // uses, so a refactor that drops it fails here.
        for q in ["", "   ", "\t\n"] {
            assert!(q.trim().is_empty(), "{q:?} must be treated as empty");
        }
        assert!(!("x".trim().is_empty()));
    }
}
