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
use walkdir::WalkDir;

#[derive(Parser)]
#[command(name = "egr", version, about = "embedding grep: hybrid BM25+vector semantic search")]
struct Cli {
    /// Index root (default: current dir). Chunks live in <root>/egr/.
    #[arg(long, global = true)]
    root: Option<PathBuf>,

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
    },
    /// Hybrid search: BM25 + vector, fused.
    Search {
        /// Natural-language query.
        query: String,
        /// Restrict results to this subpath.
        #[arg(long)]
        path: Option<String>,
        /// Top-k results (clamped 1..=100).
        #[arg(long, default_value_t = 10)]
        k: usize,
        /// Show chunk bodies.
        #[arg(long)]
        show: bool,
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

const STUB_DIM: u32 = 256;
const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;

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
    let cli = Cli::parse();
    let root = match cli.root.clone() {
        Some(r) => r,
        None => std::env::current_dir()?,
    };
    match cli.cmd {
        Cmd::Index { path, force } => cmd_index(&root, &path, force),
        Cmd::Search { query, path, k, show } => cmd_search(&root, &query, path.as_deref(), k, show),
        Cmd::Status => cmd_status(&root),
        Cmd::Drop { path, all } => cmd_drop(&root, path.as_deref(), all),
    }
}

fn canonical(p: &Path) -> Result<PathBuf> {
    p.canonicalize()
        .with_context(|| format!("path not accessible: {}", p.display()))
}

fn is_noise_dir(p: &Path) -> bool {
    // NOTE: never exclude by the tool's own name (S1) — a directory named
    // `egr` must be indexable (that includes this repo). The index dir
    // itself is excluded by exact path prefix in cmd_index.
    p.components()
        .any(|c| matches!(c.as_os_str().to_str(), Some(".git") | Some("target")))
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
fn collect_files(target: &Path, stats: &mut FileStats) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    if target.is_file() {
        stats.seen += 1;
        files.push(target.to_path_buf());
        return Ok(files);
    }
    let mut walk_errors = 0usize;
    for entry in WalkDir::new(target)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !is_noise_dir(e.path()))
    {
        match entry {
            Ok(e) => {
                if e.file_type().is_file() {
                    stats.seen += 1;
                    files.push(e.into_path());
                }
            }
            Err(_) => walk_errors += 1, // counted (§2.5), not silenced
        }
    }
    if walk_errors > 0 {
        eprintln!("warning: {walk_errors} directory-entries unreadable (permissions?)");
    }
    Ok(files)
}

fn cmd_index(root: &Path, target_in: &Path, force: bool) -> Result<()> {
    // N7: validate the target BEFORE any destructive action.
    let target = canonical(target_in)?;
    if !target.exists() {
        bail!("target does not exist: {}", target.display());
    }

    let mut stats = FileStats::default();
    let mut files = collect_files(&target, &mut stats)?;
    files.retain(|f| !is_noise_dir(f) && !under_index_dir(root, f));

    if force {
        let dir = root.join("egr");
        if dir.exists() {
            std::fs::remove_dir_all(&dir).context("force wipe")?;
        }
    }

    let mut emb = embedder::StubEmbedder::new(STUB_DIM);
    let mut st = store::Store::open(root, emb.model_id(), emb.dim())?;
    let t0 = std::time::Instant::now();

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
        let fmtime = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let fpath = f.display().to_string();
        if st.file_unchanged(&fpath, meta.len() as i64, fmtime)? {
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
        st.replace_file(&rpath, meta.len() as i64, fmtime, &rows)?;
        stats.updated += 1;
    }

    // prune vanished files under this target's scope
    stats.pruned = st.prune_missing_under(&target.display().to_string())?;
    // rebuild vector file from current DB state — STREAMED (S4):
    // bounded batches, no all-bodies/all-texts/all-vecs triple copy.
    store::rebuild_vectors_streaming(
        &st,
        &mut emb,
        store::VecBatch::MAX,
    )?;

    eprintln!(
        "indexed: {} of {} files | {} | {} chunks | {:.1}s | model={}",
        stats.updated + stats.unchanged,
        stats.seen,
        stats.skip_summary(),
        st.count()?,
        t0.elapsed().as_secs_f32(),
        emb.model_id()
    );
    stats.warn_on_skips();
    Ok(())
}

fn cmd_search(root: &Path, query: &str, path_filter: Option<&str>, k_in: usize, show: bool) -> Result<()> {
    let k = k_in.clamp(1, 100);
    if k != k_in {
        eprintln!("warning: k clamped {k_in} -> {k}");
    }
    let mut emb = embedder::StubEmbedder::new(STUB_DIM);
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

    let qvec = emb.embed_batch(&[query.to_string()])?[0].clone();
    let vi = search::VectorIndex::open(&st.vec_path)?;

    // scope: allowed chunk ids when --path given (applies to BOTH legs)
    // S8: a vanished --path scopes to empty (with a warning), never an error.
    let scope: Option<String> = match path_filter {
        Some(p) => match std::fs::canonicalize(Path::new(p)) {
            Ok(abs) => Some(abs.display().to_string()),
            Err(_) => {
                eprintln!("warning: --path {p} not accessible — returning no results");
                println!("no results");
                return Ok(());
            }
        },
        None => None,
    };
    let allowed: Option<std::collections::HashSet<i64>> = match &scope {
        Some(abs) => Some(st.ids_under_scope(abs)?.into_iter().collect()),
        None => None,
    };

    // S3: scope goes INSIDE both legs. Vector leg: scan collects the top-k
    // in-scope rows only (predicate per-row). FTS leg: scope in the WHERE.
    let fetch = (k * 4).min(vec_meta.count as usize).max(1);
    let vec_hits: Vec<(i64, f32)> = match &allowed {
        Some(set) => vi.scan(&qvec, vec_meta.count as usize)?
            .into_iter()
            .filter(|(id, _)| set.contains(id))
            .take(fetch)
            .collect(),
        None => vi.scan(&qvec, fetch)?,
    };

    let mut fts_hits: Vec<(i64, f32)> = Vec::new();
    {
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
                        Box::new(query.to_string()),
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
                    Box::new(query.to_string()),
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

    let fused = search::rrf(&vec_hits, &fts_hits, k);
    if fused.is_empty() {
        println!("no results");
        return Ok(());
    }
    let ids: Vec<i64> = fused.iter().map(|(i, _)| *i).collect();
    let resolved = st.resolve(&ids)?; // (M2) errors propagate
    for (rank, rc) in resolved.iter().enumerate() {
        let (id, score) = fused[rank];
        println!("{:>2}. {:>5.3} {}:{}", rank + 1, score, rc.1, rc.2);
        if show {
            let body = st.chunk_body(id)?;
            for line in body.lines().take(12) {
                println!("    | {line}");
            }
        }
    }
    Ok(())
}

fn cmd_status(root: &Path) -> Result<()> {
    let emb = embedder::StubEmbedder::new(STUB_DIM);
    let st = store::Store::open(root, emb.model_id(), emb.dim())?;
    let total = st.count()?;
    let paths: Vec<(String, i64)> = {
        let mut stmt = st.db.prepare("SELECT path, count(*) FROM chunks GROUP BY path ORDER BY path")?;
        let rows: Vec<rusqlite::Result<(String, i64)>> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect();
        rows.into_iter().collect::<Result<_, _>>()?
    };
    println!("root: {}", root.display());
    println!("model: {} (dim {})", emb.model_id(), emb.dim());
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

fn cmd_drop(root: &Path, path: Option<&str>, all: bool) -> Result<()> {
    let emb = embedder::StubEmbedder::new(STUB_DIM);
    let mut st = store::Store::open(root, emb.model_id(), emb.dim())?;
    if all {
        let n = st.drop_all()?;
        store::write_vectors(&st.vec_path, emb.dim(), &[], &[], emb.model_id())?;
        println!("dropped {n} chunks (all)");
    } else if let Some(p) = path {
        // S8/R5: drop must work on a vanished path — match against the
        // stored index paths, not the filesystem. Canonicalize when the
        // path still exists so relative args line up with stored abs paths.
        let qpath = std::fs::canonicalize(Path::new(p))
            .map(|a| a.display().to_string())
            .unwrap_or_else(|_| p.to_string());
        let matches = st.match_indexed_paths(&qpath)?;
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
        println!("dropped {n} chunks from {} path(s)", matches.len());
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
mod embedder;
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
