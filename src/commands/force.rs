//! `index --force`: park the old index instead of deleting it up front (D1).
//!
//! The defect this closes: `--force` used to `remove_dir_all(<root>/egr)` as
//! its FIRST act, before `backend::select` had chosen a model and before
//! `Store::open` had touched the new one. A missing model, a runtime that
//! refuses, a model/dim swap or a corrupt DB then left the user with no index
//! at all and a non-zero exit — the wipe was the only thing that completed.
//!
//! The fix cannot simply move the delete later: `--force`'s most legitimate
//! use IS the model swap, and `Store::open` refuses exactly that ("index built
//! with model X; refusing to mix") until the old `meta` rows are gone. So the
//! old index is RENAMED to a sibling — [`force_park_path`] — which frees
//! `<root>/egr` for the new identity while keeping the old bytes intact. If
//! anything fails before the new index is committed, [`Parked`]'s `Drop`
//! renames it back. The user loses an index only when a forced run actually
//! produced a replacement.
//!
//! Why a fixed sibling name and not a pid/timestamp suffix: an orphaned park
//! (the process was killed between rename and commit) must be recognisable and
//! reclaimable by the next `--force`, not accumulate. The walk excludes the
//! path by exact prefix for the same reason (`fs::under_index_dir`).

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use super::fs::force_park_path;

/// The old index, renamed aside and not yet released.
///
/// Disarmed by [`Parked::commit`]; otherwise `Drop` restores it. Drop is the
/// right place because the failure shapes here are not all `Result`s: a panic
/// in the chunker or the embedder must not cost the user their index either.
pub(super) struct Parked {
    /// `<root>/egr` — where the index must end up.
    live: PathBuf,
    /// `<root>/egr.force-parked` — where the old bytes are.
    park: PathBuf,
    armed: bool,
}

/// Move `<root>/egr` aside. `Ok` with an unarmed guard when there is nothing
/// to park (a first index), so the caller needs no `if exists` of its own.
pub(super) fn park(root: &Path) -> Result<Parked> {
    let live = root.join("egr");
    let park_dir = force_park_path(root);
    // An orphaned park means an earlier forced run died after the rename.
    // The LIVE index is the newer, better one by definition, so the orphan is
    // the thing to discard — the reverse would restore a superseded index over
    // a working one on the next unrelated failure.
    if park_dir.exists() {
        std::fs::remove_dir_all(&park_dir)
            .with_context(|| format!("clear orphaned force park {}", park_dir.display()))?;
        if !super::quiet() {
            eprintln!(
                "index --force: discarded an orphaned park from an interrupted run ({})",
                park_dir.display()
            );
        }
    }
    if !live.exists() {
        return Ok(Parked {
            live,
            park: park_dir,
            armed: false,
        });
    }
    std::fs::rename(&live, &park_dir).with_context(|| {
        format!(
            "park {} -> {} before the forced rebuild",
            live.display(),
            park_dir.display()
        )
    })?;
    if !super::quiet() {
        // Not noise: the user asked for a destructive rebuild, and the point
        // of this commit is that "where did my index go" has an answer.
        eprintln!(
            "index --force: previous index parked at {} until the rebuild succeeds",
            park_dir.display()
        );
    }
    Ok(Parked {
        live,
        park: park_dir,
        armed: true,
    })
}

impl Parked {
    /// The rebuild finished: drop the parked bytes. Consumes the guard so
    /// `Drop` cannot restore an index the user just replaced on purpose.
    ///
    /// Deliberately infallible: the new index is already complete and correct,
    /// and failing the command now would report a broken run for a leftover
    /// directory. A failed cleanup is reported on stderr instead — the park is
    /// excluded from the walk, and the next `--force` reclaims it.
    pub(super) fn commit(mut self) {
        self.armed = false;
        if self.park.exists()
            && let Err(e) = std::fs::remove_dir_all(&self.park)
        {
            eprintln!(
                "index --force: rebuilt successfully but could not remove the parked \
                 previous index {} ({e:#}); the next --force will reclaim it",
                self.park.display()
            );
        }
    }
}

impl Drop for Parked {
    fn drop(&mut self) {
        if !self.armed || !self.park.exists() {
            return;
        }
        // The new `<root>/egr` may exist as a PARTIAL build (the forced run got
        // as far as opening the store or writing some files). It must not
        // survive a failure: a half-index that reports a chunk count is worse
        // than the complete one the user had.
        if self.live.exists()
            && let Err(e) = std::fs::remove_dir_all(&self.live)
        {
            // Cannot restore either if the partial dir will not move; say so
            // rather than pretend. This is the one branch where the old index
            // is genuinely stuck under the park path.
            eprintln!(
                "index --force: could not clear the partial index {} ({e:#}); \
                 the previous index is intact at {}",
                self.live.display(),
                self.park.display()
            );
            return;
        }
        match std::fs::rename(&self.park, &self.live) {
            Ok(()) => {
                if !super::quiet() {
                    eprintln!("index --force: rebuild failed — previous index restored");
                }
            }
            Err(e) => eprintln!(
                "index --force: could not restore the previous index from {} ({e:#}); \
                 move it back to {} by hand",
                self.park.display(),
                self.live.display()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "egr-force-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&d).expect("scratch");
        d
    }

    fn seed_index(root: &Path, body: &str) {
        let dir = root.join("egr");
        std::fs::create_dir_all(&dir).expect("index dir");
        std::fs::write(dir.join("index.db"), body).expect("write db");
    }

    /// The defect: a failed forced run must leave the previous index in place.
    /// `Drop` is the mechanism, so dropping without `commit` is the exact
    /// shape of "an error happened after the park".
    #[test]
    fn dropping_without_commit_restores_the_previous_index() {
        let root = scratch("restore");
        seed_index(&root, "ORIGINAL");

        let parked = park(&root).expect("park");
        assert!(!root.join("egr").exists(), "the live index must be gone");
        assert!(force_park_path(&root).join("index.db").is_file());

        // Simulate the failure: the new index got as far as creating a partial
        // directory, then the run aborted.
        std::fs::create_dir_all(root.join("egr")).expect("partial");
        std::fs::write(root.join("egr").join("index.db"), "PARTIAL").expect("partial db");

        drop(parked);

        let body = std::fs::read_to_string(root.join("egr").join("index.db")).expect("restored");
        assert_eq!(
            body, "ORIGINAL",
            "the complete index wins over the partial one"
        );
        assert!(
            !force_park_path(&root).exists(),
            "the park must not survive the restore"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    /// The success path: the old bytes are released, and a later drop must not
    /// resurrect them over the index that just replaced them.
    #[test]
    fn commit_discards_the_park_and_disarms_the_guard() {
        let root = scratch("commit");
        seed_index(&root, "ORIGINAL");

        let parked = park(&root).expect("park");
        std::fs::create_dir_all(root.join("egr")).expect("new index");
        std::fs::write(root.join("egr").join("index.db"), "REBUILT").expect("new db");
        parked.commit();

        assert!(!force_park_path(&root).exists(), "the park is released");
        let body = std::fs::read_to_string(root.join("egr").join("index.db")).expect("new");
        assert_eq!(body, "REBUILT", "commit must not restore the old index");
        std::fs::remove_dir_all(&root).ok();
    }

    /// No previous index is not an error: a first `--force` (or `--force` on a
    /// root that was never indexed) has nothing to park and must not invent a
    /// failure the user has to work around.
    #[test]
    fn parking_a_missing_index_is_a_no_op() {
        let root = scratch("missing");
        let parked = park(&root).expect("park");
        assert!(!force_park_path(&root).exists());
        parked.commit();
        std::fs::remove_dir_all(&root).ok();
    }

    /// An orphaned park from a killed run is reclaimed, not merged into the
    /// new index and not left to accumulate.
    #[test]
    fn an_orphaned_park_is_discarded_not_restored() {
        let root = scratch("orphan");
        seed_index(&root, "LIVE");
        let orphan = force_park_path(&root);
        std::fs::create_dir_all(&orphan).expect("orphan");
        std::fs::write(orphan.join("index.db"), "SUPERSEDED").expect("orphan db");

        let parked = park(&root).expect("park");
        assert_eq!(
            std::fs::read_to_string(force_park_path(&root).join("index.db")).expect("parked"),
            "LIVE",
            "the live index is the newer one and is what gets parked"
        );
        drop(parked);
        assert_eq!(
            std::fs::read_to_string(root.join("egr").join("index.db")).expect("restored"),
            "LIVE",
            "the superseded orphan must never come back"
        );
        std::fs::remove_dir_all(&root).ok();
    }
}
