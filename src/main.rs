//! egr — embedding grep: semantic search for anything text-shaped.
//! Storage: SQLite (chunks + FTS5 BM25) + mmap'd flat int8 vector file.

mod chunker;
mod embedder;
mod search;
mod store;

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
    /// Index a file or folder (incremental by content hash).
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
    /// Index status: paths, chunk counts, model, staleness.
    Status,
    /// Remove a path (or everything with --all) from the index.
    Drop {
        path: Option<String>,
        #[arg(long)]
        all: bool,
    },
}

const STUB_DIM: u32 = 256;

fn main() -> anyhow::Result<()> {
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

fn is_indexable(p: &Path) -> bool {
    // binary sniff: NUL byte in first 8k => skip
    if let Ok(mut f) = std::fs::File::open(p) {
        use std::io::Read;
        let mut buf = [0u8; 8192];
        if let Ok(n) = f.read(&mut buf) {
            if buf[..n].contains(&0) {
                return false;
            }
        }
    }
    // reject egr's own dir and common noise dirs
    !p.components().any(|c| {
        matches!(c.as_os_str().to_str(), Some("egr") | Some(".git") | Some("target"))
    })
}

fn cmd_index(root: &Path, target: &Path, force: bool) -> Result<()> {
    if force {
        let dir = root.join("egr");
        if dir.exists() {
            std::fs::remove_dir_all(&dir).context("force wipe")?;
        }
    }
    let mut emb = embedder::StubEmbedder::new(STUB_DIM);
    let mut st = store::Store::open(root, emb.model_id(), emb.dim())?;

    let t0 = std::time::Instant::now();
    // 1. collect files
    let mut files: Vec<PathBuf> = Vec::new();
    if target.is_file() {
        files.push(target.to_path_buf());
    } else {
        for e in WalkDir::new(target)
            .into_iter()
            .filter_entry(|e| {
                let p = e.path();
                e.depth() == 0 || is_indexable(p)
            })
            .flatten()
        {
            if e.file_type().is_file() {
                files.push(e.into_path());
            }
        }
    }
    files.retain(|f| !f.starts_with(root.join("egr")));

    // 2. hash files, diff vs DB
    let mut new_chunks: Vec<store::ChunkRow> = Vec::new();
    let mut total_files = 0usize;
    let mut skipped_unchanged = 0usize;
    for f in &files {
        let Ok(meta) = std::fs::metadata(f) else { continue };
        if meta.len() > 32 * 1024 * 1024 {
            continue; // 32MB single-file cap (RAM safety)
        }
        let Ok(text) = std::fs::read_to_string(f) else { continue };
        total_files += 1;
        let fmtime = meta
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs() as i64;
        let fhash = blake3::hash(text.as_bytes()).to_hex().to_string();
        let known: Option<String> = st.db.query_row(
            "SELECT DISTINCT hash FROM chunks WHERE path=?1 AND size=?2 AND mtime=?3",
            rusqlite::params![f.to_string_lossy(), meta.len() as i64, fmtime],
            |r| r.get(0),
        ).ok();
        if known.as_deref() == Some(fhash.as_str()) {
            skipped_unchanged += 1;
            continue;
        }
        st.delete_path(&f.to_string_lossy())?;
        let chunks = chunker::chunk(&text);
        if chunks.is_empty() {
            continue;
        }
        let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
        let vecs = emb.embed_batch(&texts)?;
        let _ = vecs;
        for c in &chunks {
            new_chunks.push(store::ChunkRow {
                path: f.to_string_lossy().into_owned(),
                start_line: c.start_line,
                end_line: c.end_line,
                mtime: fmtime,
                size: meta.len() as i64,
                hash: blake3::hash(c.text.as_bytes()).to_hex().to_string(),
                body: c.text.clone(),
            });
        }
    }
    // 3. persist chunks
    if !new_chunks.is_empty() {
        st.insert_chunks(&new_chunks)?;
    }
    // 4. rebuild vector file from full DB chunk order (v1 full-rebuild
    //    semantics; milestone 2 switches to hash-cached incremental appends).
    let all_rows: Vec<(i64, String)> = {
        let mut stmt = st.db.prepare("SELECT rowid, body FROM chunks_fts ORDER BY rowid")?;
        let mut it = stmt.query([])?;
        let mut v = Vec::new();
        while let Some(r) = it.next()? {
            v.push((r.get(0)?, r.get(1)?));
        }
        v
    };
    let mut vec_rows: Vec<Vec<f32>> = Vec::with_capacity(all_rows.len());
    for (_, body) in &all_rows {
        let v = emb.embed_batch(&[body.clone()])?;
        vec_rows.push(v[0].clone());
    }
    store::write_vectors(&st.vec_path, emb.dim(), &vec_rows, emb.model_id())?;

    let n_chunks = new_chunks.len();
    let total = st.count()?;
    eprintln!(
        "indexed: {} files ({} unchanged-skipped), {} new chunks, {} total, {:.1}s, model={}",
        total_files,
        skipped_unchanged,
        n_chunks,
        total,
        t0.elapsed().as_secs_f32(),
        emb.model_id()
    );
    Ok(())
}

fn cmd_search(root: &Path, query: &str, path_filter: Option<&str>, k: usize, show: bool) -> Result<()> {
    let k = k.clamp(1, 100);
    let mut emb = embedder::StubEmbedder::new(STUB_DIM);
    let st = store::Store::open(root, emb.model_id(), emb.dim())?;
    if st.count()? == 0 {
        bail!("index empty — run `egr index <path>` first");
    }
    let qvec = emb.embed_batch(&[query.to_string()])?[0].clone();

    // vector leg: row order == rowid order (v1 invariant)
    let vi = search::VectorIndex::open(&st.vec_path)?;
    let vec_hits: Vec<(i64, f32)> = vi
        .scan(&qvec, k * 4) // oversample for fusion
        .into_iter()
        .map(|(row, s)| (row as i64 + 1, s)) // rowid starts at 1
        .collect();

    // bm25 leg (FTS5 bm25(): more negative = better)
    let mut fts_hits: Vec<(i64, f32)> = Vec::new();
    {
        let sql = if path_filter.is_some() {
            "SELECT c.id, bm25(chunks_fts) FROM chunks_fts
             JOIN chunks c ON c.id = chunks_fts.rowid
             WHERE chunks_fts MATCH ?1 AND c.path LIKE ?2 ORDER BY rank LIMIT ?3"
        } else {
            "SELECT c.id, bm25(chunks_fts) FROM chunks_fts
             JOIN chunks c ON c.id = chunks_fts.rowid
             WHERE chunks_fts MATCH ?1 ORDER BY rank LIMIT ?2"
        };
        let like = path_filter.map(|p| format!("%{p}%"));
        let mut stmt = st.db.prepare(sql)?;
        let map = |r: &rusqlite::Row| -> rusqlite::Result<(i64, f32)> {
            Ok((r.get(0)?, -r.get::<_, f32>(1)?))
        };
        let rows: Vec<_> = if let Some(l) = &like {
            stmt.query_map(rusqlite::params![query, l, (k * 4) as i64], map)?
                .flatten()
                .collect()
        } else {
            stmt.query_map(rusqlite::params![query, (k * 4) as i64], map)?
                .flatten()
                .collect()
        };
        fts_hits = rows;
    }

    let fused = search::rrf(&vec_hits, &fts_hits, k);
    if fused.is_empty() {
        println!("no results");
        return Ok(());
    }
    let ids: Vec<i64> = fused.iter().map(|(i, _)| *i).collect();
    let resolved = st.resolve(&ids)?;
    for (rank, rc) in resolved.iter().enumerate() {
        let (id, score) = fused[rank];
        println!("{:>2}. {:>5.3} {}:{}", rank + 1, score, rc.path, rc.start_line);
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
        let mut it = stmt.query([])?;
        let mut v = Vec::new();
        while let Some(r) = it.next()? {
            v.push((r.get(0)?, r.get(1)?));
        }
        v
    };
    let vec_meta = store::read_meta(&st.vec_path).ok();
    println!("root: {}", root.display());
    println!("model: {} (dim {})", emb.model_id(), emb.dim());
    println!("chunks: {total} across {} paths", paths.len());
    if let Some(m) = vec_meta {
        println!("vectors: {} rows x dim {} (int8)", m.count, m.dim);
    } else {
        println!("vectors: (none — index not built yet)");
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
        let n = st.count()?;
        st.db.execute("DELETE FROM chunks", [])?;
        st.db.execute("DELETE FROM chunks_fts", [])?;
        println!("dropped {n} chunks (all)");
        store::write_vectors(&st.vec_path, emb.dim(), &[], emb.model_id())?;
    } else if let Some(p) = path {
        let n = st.delete_path(p)?;
        println!("dropped {n} chunks from {p}");
    } else {
        bail!("specify a path or --all");
    }
    Ok(())
}
