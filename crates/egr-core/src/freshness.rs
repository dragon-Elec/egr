//! Is a citation still true? One `stat` per cited file, compared against the
//! mtime/size the index recorded for it.
//!
//! Scope: the caller asks once per EMITTED row and `StatCache` memoises by path,
//! so a run takes one syscall per distinct path that actually shipped. Nothing
//! is statted for a hit the caller then drops.
//!
//! This is a *disclosure*, not a correction: `search` never re-reads or
//! re-embeds anything, it only says how old the answer is. Before this, a hit
//! carried `path`/`line` and nothing about when the index last saw that file,
//! so an agent could quote a line that had moved or was gone — the index is
//! only ever as current as the last `egr index` run.
//!
//! Where the facts come from: `chunks.mtime`/`chunks.size` are stamped on every
//! chunk row by `Store::replace_file`, from the same `metadata()` call the
//! chunker read the bytes with. So "indexed_mtime" is the file's mtime at index
//! time, per file, not a per-chunk timestamp.
//!
//! Three deliberate design points:
//!
//! 1. **mtime is compared in whole seconds.** The index stores
//!    `duration_since(UNIX_EPOCH).as_secs()`; `SystemTime` on the live file has
//!    nanoseconds. Comparing the full precision would report `changed` for every
//!    file whose index was written between two sub-second writes — a false
//!    alarm on the one field that must not cry wolf.
//! 2. **`unknown` is a first-class answer.** A stat that fails for a reason that
//!    is not "gone" (EACCES on a parent, EIO, ELOOP) says nothing about whether
//!    the citation is right. Reporting `fresh` there would be a claim we cannot
//!    back, and §2.6 forbids that trade — so it is `unknown`, and the reason is
//!    named on stderr.
//! 3. **A stat cannot see content.** Same size, same mtime, different bytes
//!    (someone restored an older copy, `cp -p`, a build rewrote a file inside
//!    the same second) reads `fresh`. That is honest for what a stat can prove
//!    and is tested explicitly; verifying content would mean reading every hit,
//!    which is exactly the cost this feature exists to avoid.

use std::collections::HashMap;
use std::time::UNIX_EPOCH;

/// How a cited path relates to what the index recorded for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stale {
    /// Live mtime and size match the indexed values.
    Fresh,
    /// The path exists but differs — the line numbers may have moved.
    Changed,
    /// Nothing at the path (or a parent component is no longer a directory).
    Deleted,
    /// Could not stat it for any reason other than absence.
    Unknown,
}

impl Stale {
    pub fn as_str(self) -> &'static str {
        match self {
            Stale::Fresh => "fresh",
            Stale::Changed => "changed",
            Stale::Deleted => "deleted",
            Stale::Unknown => "unknown",
        }
    }
}

/// One citation's freshness verdict plus the DB value it was judged against, so
/// both travel on the wire (`stale`, `indexed_mtime`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Freshness {
    pub stale: Stale,
    /// Unix seconds, as recorded by `egr index`. Emitted even when the verdict
    /// is `deleted`/`unknown` — "when we looked" is useful precisely then.
    pub indexed_mtime: i64,
}

/// The three things a `stat` can actually tell us, kept distinct because
/// collapsing `Gone` into `Unknown` (or the reverse) is exactly the silent lie
/// this module exists to prevent.
#[derive(Debug, Clone, Copy)]
enum Live {
    Stat {
        mtime: i64,
        size: i64,
    },
    /// Definitively absent: `NotFound`, or a parent that is no longer a dir.
    Gone,
    /// Could not stat it for any other reason — says nothing about truth.
    Unknown,
}

/// Per-run `stat` memo, keyed by path.
///
/// `--per-file 3` means the same file can legitimately occupy three ranks, and
/// a `stat` per ROW would triple the syscalls for one answer. Chunks of one file
/// all carry that file's mtime/size, so the live stat is what is shared, not the
/// verdict — keying on the path is exact, not an approximation.
///
/// Scope, precisely: the caller asks once per EMITTED row (`commands::search`
/// calls this inside both emit loops, not in a pre-pass), so the memo is what
/// makes this "one syscall per distinct path that shipped".
///
/// The win here is small and it was measured, not guessed: a warm `stat` on
/// this box costs **1.25 µs** (62 files × 200 rounds, `/media/ray/data`), so
/// the worst case the contract allows — `--detail paths --k 100` over 100
/// distinct files — adds **0.13 ms**. Against a search measured in tens of
/// milliseconds that is noise, which is why freshness is emitted at every
/// detail level instead of being gated behind `snippet`. This cache exists for
/// correctness of the "one stat per path" claim, not for speed.
#[derive(Default)]
pub struct StatCache {
    seen: HashMap<String, Live>,
}

impl StatCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Verdict for one citation. Never fails: an unstattable path is `Unknown`,
    /// because that is the only claim a failed stat supports.
    pub fn check(&mut self, path: &str, indexed_mtime: i64, indexed_size: i64) -> Freshness {
        let live = match self.seen.get(path) {
            Some(v) => *v,
            None => {
                let v = stat_live(path);
                self.seen.insert(path.to_string(), v);
                v
            }
        };
        Freshness {
            stale: verdict(live, indexed_mtime, indexed_size),
            indexed_mtime,
        }
    }
}

/// `True` when the path is definitively gone, as opposed to merely unreadable.
/// Same two-error rule as `store::chunks::is_indexed_file`: `NotFound` is
/// absence, and `NotADirectory` means a parent component became a file, so the
/// stored path cannot exist.
fn definitely_absent(kind: std::io::ErrorKind) -> bool {
    matches!(
        kind,
        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
    )
}

fn verdict(live: Live, indexed_mtime: i64, indexed_size: i64) -> Stale {
    match live {
        Live::Stat { mtime, size } if mtime == indexed_mtime && size == indexed_size => {
            Stale::Fresh
        }
        Live::Stat { .. } => Stale::Changed,
        Live::Gone => Stale::Deleted,
        // Not evidence of absence, and not evidence of a match. The reason was
        // already named on stderr inside `stat_live`.
        Live::Unknown => Stale::Unknown,
    }
}

/// One `stat`, with the gone-vs-unknown split made here because this is where
/// the error kind is still available.
fn stat_live(path: &str) -> Live {
    match std::fs::metadata(path) {
        Ok(m) => {
            let mtime = match m.modified() {
                Ok(t) => match t.duration_since(UNIX_EPOCH) {
                    Ok(d) => d.as_secs() as i64,
                    Err(e) => {
                        // Pre-1970 mtime: the index stores unix seconds too, so
                        // it cannot match anyway. Name it and compare on 0
                        // rather than silently reporting a stale claim.
                        eprintln!(
                            "warning: {path}: mtime is before the unix epoch ({e}) — \
                             comparing as 0, freshness may read 'changed'"
                        );
                        0
                    }
                },
                Err(e) => {
                    eprintln!("warning: {path}: cannot read mtime ({e}) — reporting stale=unknown");
                    return Live::Unknown;
                }
            };
            Live::Stat {
                mtime,
                size: m.len() as i64,
            }
        }
        Err(e) if definitely_absent(e.kind()) => Live::Gone,
        Err(e) => {
            // Not evidence of absence: an unreadable parent, a symlink loop or
            // an I/O error says nothing about the citation's truth. `unknown`
            // is the only defensible answer — never `fresh`.
            eprintln!("warning: {path}: stat failed ({e}) — reporting stale=unknown");
            Live::Unknown
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("egr-test-fresh-{tag}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Write `text` to `path`, then hand back the mtime/size an index run would
    /// have stored — exactly the two values `cmd_index` stamps.
    fn indexed(path: &std::path::Path, text: &str) -> (i64, i64) {
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(text.as_bytes()).unwrap();
        drop(f);
        let m = std::fs::metadata(path).unwrap();
        let mtime = m
            .modified()
            .unwrap()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        (mtime, m.len() as i64)
    }

    #[test]
    fn untouched_file_is_fresh() {
        let dir = tmpdir("fresh");
        let p = dir.join("a.txt");
        let (mtime, size) = indexed(&p, "alpha\nbeta\n");
        let mut cache = StatCache::new();
        let f = cache.check(p.to_str().unwrap(), mtime, size);
        assert_eq!(f.stale, Stale::Fresh, "got {f:?}");
        assert_eq!(f.indexed_mtime, mtime, "indexed_mtime must be the DB value");
    }

    /// Size differs => changed. A growing file is the common case (a log, an
    /// append) and is detectable without reading a byte.
    #[test]
    fn size_change_is_changed() {
        let dir = tmpdir("size");
        let p = dir.join("a.txt");
        let (mtime, size) = indexed(&p, "alpha\n");
        // Same mtime second is impossible to force portably; pass the stored
        // values explicitly so ONLY size differs — that isolates the field.
        std::fs::write(&p, "alpha\nbeta\n").unwrap();
        let mut cache = StatCache::new();
        let f = cache.check(p.to_str().unwrap(), mtime, size);
        assert_eq!(f.stale, Stale::Changed, "size mismatch must be changed");
    }

    /// mtime differs at identical size => changed. This is the shape a
    /// same-length edit produces (`yes` -> `yew`), which a size-only check
    /// would call fresh.
    #[test]
    fn mtime_change_is_changed() {
        let dir = tmpdir("mtime");
        let p = dir.join("a.txt");
        let (mtime, size) = indexed(&p, "alpha\n");
        let mut cache = StatCache::new();
        // Same bytes on disk; the INDEX claims a different second.
        let f = cache.check(p.to_str().unwrap(), mtime - 1, size);
        assert_eq!(f.stale, Stale::Changed, "mtime mismatch must be changed");
    }

    #[test]
    fn missing_file_is_deleted() {
        let dir = tmpdir("deleted");
        let p = dir.join("gone.txt");
        let mut cache = StatCache::new();
        let f = cache.check(p.to_str().unwrap(), 1_700_000_000, 42);
        assert_eq!(f.stale, Stale::Deleted);
        // "When we looked" is still reported, and still the DB's value.
        assert_eq!(f.indexed_mtime, 1_700_000_000);
    }

    /// A path whose PARENT became a file cannot exist: `NotADirectory`. Same
    /// rule `is_indexed_file` uses to prune, so the two never disagree about
    /// what "gone" means.
    #[test]
    fn parent_is_a_file_is_deleted() {
        let dir = tmpdir("notdir");
        let parent = dir.join("d");
        std::fs::write(&parent, "now a file").unwrap();
        let child = parent.join("x.txt");
        let mut cache = StatCache::new();
        let f = cache.check(child.to_str().unwrap(), 1, 1);
        assert_eq!(
            f.stale,
            Stale::Deleted,
            "a parent component that is now a file is definitive absence"
        );
    }

    /// A stat failure that is NOT absence must read `unknown`, never `fresh`
    /// and never `deleted`. A symlink loop is the portable way to produce one:
    /// `a -> b`, `b -> a` gives ELOOP, which is neither NotFound nor
    /// NotADirectory. (`chmod 000` would be flakier — it does not deny a root
    /// test runner.)
    #[test]
    fn unstattable_path_is_unknown() {
        let dir = tmpdir("unknown");
        let a = dir.join("loop_a");
        let b = dir.join("loop_b");
        std::os::unix::fs::symlink(&b, &a).unwrap();
        std::os::unix::fs::symlink(&a, &b).unwrap();
        let mut cache = StatCache::new();
        let f = cache.check(a.to_str().unwrap(), 1, 1);
        assert_eq!(
            f.stale,
            Stale::Unknown,
            "a failed stat that is not absence must not claim fresh or deleted"
        );
    }

    /// A stat cannot see content. Same size, same second, different bytes reads
    /// `fresh` — and that is the honest answer for this check, not a bug. The
    /// contract is "the file looks the way it looked when we indexed it",
    /// which is strictly weaker than "the bytes are the same"; the alternative
    /// is reading every hit, i.e. the cost this feature exists to avoid.
    #[test]
    fn same_size_and_second_reads_fresh_even_if_content_changed() {
        // The stored mtime is whole seconds (this module's rule 1), so the two
        // writes below only share it while the wall clock stays in one second.
        // Start just past a boundary so the window is ~990 ms instead of
        // "whatever is left of this second": the suite is 12 threads on 6
        // cores and this test failed exactly that way once in four runs
        // (2026-11-24, Changed vs Fresh, no code change involved).
        let now = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(
            u64::from(1000 - now.subsec_millis()) + 5,
        ));
        let dir = tmpdir("content");
        let p = dir.join("a.txt");
        let (mtime, size) = indexed(&p, "aaaa\n");
        // Same byte count, different content, no mtime bump in the comparison
        // because the STORED value is reused — a real rewrite would usually
        // move mtime, and the `mtime_change_is_changed` test covers that arm.
        std::fs::write(&p, "bbbb\n").unwrap();
        let mut cache = StatCache::new();
        let f = cache.check(p.to_str().unwrap(), mtime, size);
        assert_eq!(
            f.stale,
            Stale::Fresh,
            "same size + same stored mtime must read fresh: a stat cannot see bytes"
        );
    }

    /// The memo must not change answers: two checks on one path agree, and a
    /// file deleted between two checks keeps the FIRST verdict (the stat is
    /// taken once per run by design — one answer per path, not two).
    #[test]
    fn cache_is_consistent_within_a_run() {
        let dir = tmpdir("cache");
        let p = dir.join("a.txt");
        let (mtime, size) = indexed(&p, "alpha\n");
        let mut cache = StatCache::new();
        let first = cache.check(p.to_str().unwrap(), mtime, size);
        std::fs::remove_file(&p).unwrap();
        let second = cache.check(p.to_str().unwrap(), mtime, size);
        assert_eq!(first.stale, Stale::Fresh);
        assert_eq!(
            second, first,
            "one stat per path per run: the memo is the definition, not a bug"
        );
    }
}
