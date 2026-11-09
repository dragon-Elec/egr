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
    p.components()
        .any(|c| matches!(c.as_os_str().to_str(), Some("egr") | Some(".git") | Some("target")))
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
    files.retain(|f| !is_noise_dir(f));
    // count what collect_files already decided to skip loudly
    for f in &files {
        let Ok(meta) = std::fs::metadata(f) else {
            stats.failed += 1;
            continue;
        };
        if meta.len() > MAX_FILE_BYTES {
            stats.too_big += 1;
        }
    }
    let over_count = stats.too_big;

    if force {
        let dir = root.join("egr");
        if dir.exists() {
            std::fs::remove_dir_all(&dir).context("force wipe")?;
        }
    }

    let mut emb = embedder::StubEmbedder::new(STUB_DIM);
    let mut st = store::Store::open(root, emb.model_id(), emb.dim())?;
    let t0 = std::time::Instant::now();

    let mut new_chunks: Vec<store::ChunkRow> = Vec::new();
    for f in &files {
        let Ok(meta) = std::fs::metadata(f) else {
            stats.failed += 1;
            continue;
        };
        if meta.len() > MAX_FILE_BYTES {
            stats.too_big += 1;
            let _ = over_count;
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
        let pathbuf = f.clone();
        let chunks = chunker::chunk(&text);
        let rows: Vec<store::ChunkRow> = chunks
            .iter()
            .map(|c| store::ChunkRow {
                path: pathbuf.display().to_string(),
                start_line: c.start_line,
                end_line: c.end_line,
                hash: blake3::hash(c.text.as_bytes()).to_hex().to_string(),
                body: c.text.clone(),
            })
            .collect();
        for r in &rows {
            new_chunks.push(r.clone());
        }
        let rpath = pathbuf.display().to_string();
        st.replace_file(&rpath, meta.len() as i64, fmtime, &rows)?;
        stats.updated += 1;
    }

    // prune vanished files under this target's scope
    stats.pruned = st.prune_missing_under(&target.display().to_string())?;

    // rebuild vector file from current DB state (full-rebuild semantics, v1)
    let bodies: Vec<(i64, String)> = st.all_chunk_bodies()?;
    let mut texts: Vec<String> = bodies.iter().map(|(_, b)| b.clone()).collect();
    let vecs = emb.embed_batch(&texts)?;
    texts.clear();
    let rowids: Vec<i64> = bodies.iter().map(|(id, _)| *id).collect();
    store::write_vectors(&st.vec_path, emb.dim(), &vecs, &rowids, emb.model_id())?;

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
    let allowed: Option<std::collections::HashSet<i64>> = match path_filter {
        Some(p) => {
            let abs = canonical(Path::new(p))?.display().to_string();
            let ids = st.ids_under_prefix(&abs)?;
            if ids.is_empty() {
                println!("no results");
                return Ok(());
            }
            Some(ids.into_iter().collect())
        }
        None => None,
    };

    let mut vec_hits = vi.scan(&qvec, (k * 4).min(vec_meta.count as usize))?;
    vec_hits.retain(|(id, _)| allowed.as_ref().map_or(true, |s| s.contains(id)));

    let mut fts_hits: Vec<(i64, f32)> = Vec::new();
    {
        let mut stmt = st.db.prepare(
            "SELECT c.id, bm25(chunks_fts) FROM chunks_fts
             JOIN chunks c ON c.id = chunks_fts.rowid
             WHERE chunks_fts MATCH ?1 ORDER BY rank LIMIT ?2",
        )?;
        let rows: Vec<rusqlite::Result<(i64, f32)>> = stmt
            .query_map(rusqlite::params![query, (k * 4) as i64], |r| {
                Ok((r.get::<_, i64>(0)?, -r.get::<_, f32>(1)?))
            })?
            .collect();
        for row in rows {
            fts_hits.push(row?); // propagate SQL errors (M1)
        }
    }
    fts_hits.retain(|(id, _)| allowed.as_ref().map_or(true, |s| s.contains(id)));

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
    let mut emb = embedder::StubEmbedder::new(STUB_DIM);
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
    let mut emb = embedder::StubEmbedder::new(STUB_DIM);
    let mut st = store::Store::open(root, emb.model_id(), emb.dim())?;
    if all {
        let n = st.drop_all()?;
        store::write_vectors(&st.vec_path, emb.dim(), &[], &[], emb.model_id())?;
        println!("dropped {n} chunks (all)");
    } else if let Some(p) = path {
        let abs = canonical(Path::new(p))?.display().to_string();
        let n = st.delete_path(&abs)?;
        if n == 0 {
            bail!("not indexed: {abs}");
        }
        println!("dropped {n} chunks from {abs}");
        let bodies = st.all_chunk_bodies()?;
        let mut texts: Vec<String> = bodies.iter().map(|(_, b)| b.clone()).collect();
        let vecs = emb.embed_batch(&texts)?;
        texts.clear();
        let rowids: Vec<i64> = bodies.iter().map(|(id, _)| *id).collect();
        store::write_vectors(&st.vec_path, emb.dim(), &vecs, &rowids, emb.model_id())?;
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
