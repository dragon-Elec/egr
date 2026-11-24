//! `egr verify`: check a quoted citation against live bytes.
//!
//! A hit from `search`/`quick` already carries `quote`, `locator`, `stale` and
//! `indexed_mtime`, but nothing lets a consumer check that quote against the
//! file as it is NOW. This command does one thing: read the cited file, locate
//! the quote in its bytes, and say where it is and whether the index still
//! describes the file.
//!
//! Deliberate choices:
//!
//! 1. **Byte offset, not character offset.** The quote is matched against the
//!    raw bytes (`&[u8]`), so the answer is exact for any encoding and a
//!    `byte_offset` can be fed straight back into a byte-addressed reader.
//! 2. **`crlf` is a fact about the file**, not about the quote: a citation made
//!    from a CRLF file and re-checked against an LF one is a real difference,
//!    and the line number would have shifted for every line after the first.
//! 3. **A missing file is a verification result, not a command failure.**
//!    `found:false` with `stale:"deleted"` and exit 0 — the caller asked a
//!    question and got an answer. Only an unreadable file (EACCES, EIO) is an
//!    error, because it says nothing about whether the citation is true.
//! 4. **A requested line past EOF is reported, not crashed on.** It is a
//!    malformed citation: `found:false` plus a stderr note naming the file's
//!    real line count.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use crate::freshness::{Stale, StatCache};
use crate::store;

/// The `egr verify` argv. Lives here rather than in `main.rs` because that file
/// is at its 35,840 B cap; the flag docs belong next to the code they govern.
#[derive(clap::Args)]
pub(crate) struct VerifyArgs {
    /// The citation, as `PATH:LINE` (e.g. `src/main.rs:42`).
    pub path_line: String,
    /// The quoted text to locate in the live file, byte-for-byte.
    #[arg(long)]
    pub quote: String,
}

/// One verification answer, already in the shape the JSON object carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Verdict {
    pub found: bool,
    pub byte_offset: Option<usize>,
    pub line: Option<usize>,
    pub crlf: bool,
    pub stale: Stale,
}

/// The pure part: locate `quote` in `bytes` and compute the file facts. Kept
/// separate from the I/O so the tests below can drive every arm without a
/// filesystem.
pub(crate) fn verdict_in_bytes(bytes: &[u8], quote: &str, requested_line: usize) -> Verdict {
    let crlf = bytes.windows(2).any(|w| w == b"\r\n");
    // A file with N newlines has N lines when the last byte is a newline, and
    // N+1 when it is not. An empty file has 0.
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count();
    let line_count = if bytes.is_empty() {
        0
    } else if bytes.last() == Some(&b'\n') {
        newlines
    } else {
        newlines + 1
    };
    if requested_line > line_count {
        return Verdict {
            found: false,
            byte_offset: None,
            line: None,
            crlf,
            // The verdict on the FILE is unaffected by a malformed citation;
            // freshness is filled in by the caller.
            stale: Stale::Unknown,
        };
    }
    let q = quote.as_bytes();
    // An empty quote would match at offset 0 and claim a citation it cannot
    // check (constraint 9's shape: never answer confidently on no input).
    let off = if q.is_empty() {
        None
    } else {
        bytes.windows(q.len()).position(|w| w == q)
    };
    match off {
        Some(o) => Verdict {
            found: true,
            byte_offset: Some(o),
            line: Some(bytes[..o].iter().filter(|&&b| b == b'\n').count() + 1),
            crlf,
            stale: Stale::Unknown,
        },
        None => Verdict {
            found: false,
            byte_offset: None,
            line: None,
            crlf,
            stale: Stale::Unknown,
        },
    }
}

pub(crate) fn cmd_verify(root: &Path, path_line: &str, quote: &str, json: bool) -> Result<()> {
    let (path_str, line_str) = path_line.rsplit_once(':').ok_or_else(|| {
        anyhow::anyhow!("citation must be PATH:LINE (got '{path_line}') — e.g. src/main.rs:42")
    })?;
    let requested_line: usize = line_str.trim().parse().with_context(|| {
        format!("line number in '{path_line}' is not a number — e.g. src/main.rs:42")
    })?;

    let path: PathBuf = if Path::new(path_str).is_absolute() {
        PathBuf::from(path_str)
    } else {
        root.join(path_str)
    };

    let mut v = match std::fs::read(&path) {
        Ok(bytes) => verdict_in_bytes(&bytes, quote, requested_line),
        // Same two-error rule `store::chunks::is_indexed_file` and
        // `freshness` use: NotFound is absence, NotADirectory means a parent
        // component became a file so the stored path cannot exist.
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            Verdict {
                found: false,
                byte_offset: None,
                line: None,
                crlf: false,
                stale: Stale::Deleted,
            }
        }
        Err(e) => {
            // Not evidence of absence: an unreadable file says nothing about
            // the citation's truth, so it must not be reported as `deleted`.
            return Err(e).context(format!(
                "cannot read {} — the citation cannot be checked",
                path.display()
            ));
        }
    };
    // Freshness is a statement about the FILE, so it is filled in even when the
    // quote was not found and even when the requested line was past EOF.
    if v.stale != Stale::Deleted {
        v.stale = freshness(root, &path)?;
    }
    // A malformed citation is still an answer: say so on stderr so a human does
    // not read `found:false` as "the quoted text is gone" (stdout is the JSON
    // contract and stays one object).
    if v.line.is_none() && !crate::commands::quiet() {
        if let Ok(bytes) = std::fs::read(&path) {
            let lines = bytes.iter().filter(|&&b| b == b'\n').count();
            if requested_line > lines {
                eprintln!(
                    "warning: {}:{} is past EOF (file has {lines} newlines) — quoting the file, \
                     not the line",
                    path.display(),
                    requested_line
                );
            }
        }
    }

    if json {
        let opt = |x: Option<usize>| x.map(|n| n.to_string()).unwrap_or_else(|| "null".into());
        println!(
            "{{\"found\":{},\"byte_offset\":{},\"line\":{},\"crlf\":{},\"stale\":{}}}",
            v.found,
            opt(v.byte_offset),
            opt(v.line),
            v.crlf,
            crate::commands::json_str(v.stale.as_str())
        );
    } else {
        let opt = |x: Option<usize>| x.map(|n| n.to_string()).unwrap_or_else(|| "-".into());
        println!(
            "found: {}\nbyte_offset: {}\nline: {}\ncrlf: {}\nstale: {}",
            v.found,
            opt(v.byte_offset),
            opt(v.line),
            v.crlf,
            v.stale.as_str()
        );
    }
    Ok(())
}

/// Freshness of the cited file against the index, when the root has one.
///
/// Looked up by the file's stored ABSOLUTE path: `index` stamps
/// `f.display()` for a walker rooted at the canonical root, so a citation typed
/// relative to `--root` must be resolved before the comparison or every answer
/// would be `unknown`. Absence from the index is a legitimate `unknown` (a tree
/// that was never indexed); a database error is not, and propagates.
fn freshness(root: &Path, path: &Path) -> Result<Stale> {
    let Some(st) = store::Store::open_existing(root)? else {
        return Ok(Stale::Unknown);
    };
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let key = key.display().to_string();
    let row = st.db.query_row(
        "SELECT mtime, size FROM files WHERE path=?1",
        [&key],
        |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)),
    );
    match row {
        Ok((mtime, size)) => {
            let mut cache = StatCache::new();
            return Ok(cache.check(&key, mtime, size).stale);
        }
        // `unknown` here would be a lie about a database failure: the file IS
        // in the index or the query is broken, and those are different facts.
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(Stale::Unknown),
        Err(e) => Err(e).context("read the index's files table"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quote that is present: the offset and line are the ones a byte reader
    /// would compute, and CRLF is reported as the file's fact.
    #[test]
    fn finds_a_quote_and_reports_its_position() {
        let bytes = b"line one\r\nline two has the quote\r\nline three\r\n";
        let v = verdict_in_bytes(bytes, "the quote", 2);
        assert!(v.found);
        assert_eq!(v.byte_offset, Some(23));
        assert_eq!(v.line, Some(2));
        assert!(v.crlf, "a file with CRLF line endings must say so");
        // The byte offset must actually address the quote.
        let off = v.byte_offset.unwrap();
        assert_eq!(&bytes[off..off + "the quote".len()], b"the quote");
    }

    /// Not found: no claim about a position, and never a made-up offset.
    #[test]
    fn missing_quote_is_not_found_with_null_position() {
        let v = verdict_in_bytes(b"alpha\nbeta\n", "gamma", 1);
        assert!(!v.found);
        assert_eq!(v.byte_offset, None);
        assert_eq!(v.line, None);
        assert!(!v.crlf);
    }

    /// A requested line past EOF is a malformed citation: not found, no
    /// position, no panic. `bytes` with one newline has one line.
    #[test]
    fn line_past_eof_is_not_found() {
        let v = verdict_in_bytes(b"only line\n", "only line", 5);
        assert!(!v.found);
        assert_eq!(v.line, None);
        // The same file's line 1 is valid, so the boundary is the line count
        // and not "any quote in a file with a line number".
        let ok = verdict_in_bytes(b"only line\n", "only line", 1);
        assert!(ok.found);
        assert_eq!(ok.line, Some(1));
        // No trailing newline: the last line still counts.
        let no_nl = verdict_in_bytes(b"a\nb", "b", 2);
        assert!(no_nl.found, "a final line without a newline is line 2");
        assert_eq!(no_nl.line, Some(2));
    }

    /// An empty file has zero lines and nothing to find.
    #[test]
    fn empty_file_and_empty_quote_never_claim_a_hit() {
        let v = verdict_in_bytes(b"", "anything", 1);
        assert!(!v.found);
        assert_eq!(v.line, None);
        // An empty quote would match at offset 0 and assert a citation it
        // never checked; refusal is the only honest answer.
        let v = verdict_in_bytes(b"alpha\n", "", 1);
        assert!(!v.found, "an empty quote must not match at offset 0");
        assert_eq!(v.byte_offset, None);
    }

    /// A multi-line quote is located by its first byte, and the reported line
    /// is where it starts.
    #[test]
    fn multiline_quote_reports_its_first_line() {
        let bytes = b"a\nb\nc\nd\n";
        let v = verdict_in_bytes(bytes, "b\nc", 2);
        assert!(v.found);
        assert_eq!(v.byte_offset, Some(2));
        assert_eq!(v.line, Some(2));
    }
}
