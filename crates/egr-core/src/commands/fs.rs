//! Filesystem side of `index`: path canonicalization, the walk exclusion
//! rules, and the file collector.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use super::FileStats;

pub(crate) const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;

pub(crate) fn canonical(p: &Path) -> Result<PathBuf> {
    p.canonicalize()
        .with_context(|| format!("path not accessible: {}", p.display()))
}

pub(crate) fn is_noise_dir(p: &Path) -> bool {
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
///
/// The `--force` park is excluded too, and for the same reason it is a
/// SIBLING rather than a child: a `--force` run renames `<root>/egr` to
/// [`force_park_path`] so a failure can restore it (D1), and a park left by a
/// run that was killed between the rename and the cleanup must not be walked
/// as if it were content. Still exact-path — a user directory named
/// `egr.force-parked` at any OTHER depth is untouched.
pub(crate) fn under_index_dir(root: &Path, p: &Path) -> bool {
    p.starts_with(root.join("egr")) || p.starts_with(force_park_path(root))
}

/// Where a `--force` run parks the index it is about to replace.
///
/// One fixed leaf, so a park orphaned by a crash is recognisable and
/// reclaimable by the next `--force` run rather than accumulating per pid.
/// Deliberately NOT under `<root>/egr` — that directory is what is being
/// renamed away.
pub(crate) fn force_park_path(root: &Path) -> PathBuf {
    root.join("egr.force-parked")
}

/// Collect files under target (or the single file itself). Errors from the
/// walk are counted, not swallowed.
///
/// Uses the `ignore` crate (ripgrep's own walker) so `.gitignore`,
/// `.ignore`, `.rgignore` and global git excludes are respected for free.
/// This closes SPEC §9.2 — the last footgun where pointing egr at a repo
/// pulled in `node_modules/` or `target/` and produced an index nobody
/// wanted. `.git` itself is still skipped unconditionally.
pub(crate) fn collect_files(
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
        builder
            .ignore(false)
            .git_ignore(false)
            .git_global(false)
            .git_exclude(false);
    }
    // S1: exclude only the real index dir and .git, by exact path, at WALK
    // time (so stats.seen never counts index artifacts). The `--force` park
    // is excluded for the same reason: it is a previous index, not content
    // (see `force_park_path`).
    let target_owned = target.to_path_buf();
    let index_owned = index_dir.clone();
    let park_owned = force_park_path(root);
    builder.filter_entry(move |e| {
        let p = e.path();
        if e.depth() == 0 {
            return true;
        }
        if p.starts_with(&index_owned) || p.starts_with(&park_owned) {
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
