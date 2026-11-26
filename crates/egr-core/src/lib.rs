//! egr core — everything that does not call a model or parse argv.
//!
//! Error-handling contract (review 2026-11-09, second-pass finding):
//! every fallible operation either (a) propagates via `?`, or (b) is counted
//! into a named telemetry category that the command reporting line must
//! surface. No `.ok()`, no silenced `.flatten()`, no `let _ =` on Results.
//! Silent successes are spec violations.
//!
//! This crate used to be the modules of the `egr` binary. The split keeps every
//! module path intact (`crate::store::…` is now `egr_core::store::…`) and makes
//! the boundary explicit; the binary parses argv and dispatches into here.

use std::path::{Path, PathBuf};

/// The checkout this build belongs to, for the artifact and fixture paths that
/// used to ride on `CARGO_MANIFEST_DIR` (models/, probe/corpus, bench/).
///
/// Resolved at RUN time, in this order:
///
/// 1. `EGR_REPO_ROOT` from the environment — what a lane or a test sets to pin
///    itself to one checkout.
/// 2. The nearest ancestor of `current_exe()` that looks like the repo root,
///    then (same test) of cargo's run-time `CARGO_MANIFEST_DIR`. Repo shape is
///    a directory holding BOTH `models/` and `Cargo.toml`; `models/` is the
///    discriminator because every workspace member has a `Cargo.toml` and only
///    the root has the weights tree.
/// 3. The checkout this crate was COMPILED in — `CARGO_MANIFEST_DIR` two
///    levels up — unchanged, as the last resort.
///
/// Why the baked value is not first: every checkout shares one
/// `CARGO_TARGET_DIR` (`.cargo/config.toml`, deliberate — see `AGENTS.md`), and
/// artifacts are reused by mtime across checkouts, so the path baked by
/// whichever worktree compiled last is what every other worktree's binaries
/// carry. Measured 2026-11-26: one test binary read `models/potion` from
/// `scratch/egr-base` in one run and `scratch/egr-rustfix` in the next, so the
/// same suite reported different failure counts per lane.
///
/// Why it is a compile-time `env!` and not a build-script `rustc-env`:
/// Cargo REPLAYS `rustc-env` values into the ENVIRONMENT of the processes it
/// runs, so a `cargo:rustc-env=EGR_REPO_ROOT=…` silently overwrote a lane's
/// `EGR_REPO_ROOT=` pin for `cargo test` with whichever path the last compiler
/// baked. Measured 2026-11-26: the shell exported one checkout and the test
/// process's `/proc/self/environ` carried another; verified in a two-file crate
/// that a build script's `rustc-env` reaches the test's environment.
/// `env!("CARGO_MANIFEST_DIR")` cannot do that — it is a compile-time constant
/// with no runtime side effect, so the documented pin works again.
pub fn repo_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let baked = manifest_dir.ancestors().nth(2).unwrap_or(manifest_dir);
    resolve(
        std::env::var_os("EGR_REPO_ROOT")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
        std::env::current_exe().ok(),
        std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from),
        baked,
    )
}

/// [`repo_root`] with its inputs handed in, so a test can drive every branch
/// without touching process-global env.
fn resolve(
    pinned: Option<PathBuf>,
    exe: Option<PathBuf>,
    manifest: Option<PathBuf>,
    baked: &Path,
) -> PathBuf {
    if let Some(p) = pinned {
        return p;
    }
    if let Some(p) = exe.as_deref().and_then(walk_up_for_repo_shape) {
        return p;
    }
    if let Some(p) = manifest.as_deref().and_then(walk_up_for_repo_shape) {
        return p;
    }
    PathBuf::from(baked)
}

/// Nearest ancestor (self included) holding both `models/` and `Cargo.toml`.
fn walk_up_for_repo_shape(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|d| {
            d.join("Cargo.toml").is_file() && d.join("models").is_dir()
        })
        .map(Path::to_path_buf)
}

#[cfg(test)]
mod repo_root_tests {
    use super::*;

    /// A fixture tree under the temp dir; `tag` keeps concurrent tests apart.
    fn fixture(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("egr-repo-root-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    fn repo_shape(at: &Path) {
        std::fs::create_dir_all(at.join("models")).unwrap();
        std::fs::write(at.join("Cargo.toml"), "[workspace]\n").unwrap();
    }

    #[test]
    fn the_walk_finds_the_nearest_ancestor_with_models_and_a_manifest() {
        let root = fixture("walk");
        let deep = root.join("crates/member/src");
        repo_shape(&root);
        std::fs::create_dir_all(&deep).unwrap();
        assert_eq!(
            walk_up_for_repo_shape(&deep).as_deref(),
            Some(root.as_path())
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_manifest_without_models_is_a_member_not_the_root() {
        // The discriminator is `models/`, not the manifest: crates/egr-core has
        // a Cargo.toml too, and stopping there would resolve to a path with no
        // artifacts under it.
        let root = fixture("member");
        let member = root.join("crates/member");
        std::fs::create_dir_all(&member).unwrap();
        std::fs::write(member.join("Cargo.toml"), "[package]\n").unwrap();
        assert_ne!(
            walk_up_for_repo_shape(&member).as_deref(),
            Some(member.as_path())
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_pin_wins_over_the_walk_which_wins_over_the_baked_value() {
        let root = fixture("order");
        let pinned = root.join("pinned");
        let walked = root.join("walked");
        let manifest = walked.join("crates/member/src");
        repo_shape(&pinned);
        repo_shape(&walked);
        std::fs::create_dir_all(&manifest).unwrap();
        std::fs::create_dir_all(root.join("nothing/bin")).unwrap();
        let exe = walked.join("target/iterate/deps/egr-test");
        let baked = Path::new("/baked/at/compile/time");

        assert_eq!(
            resolve(
                Some(pinned.clone()),
                Some(exe.clone()),
                Some(manifest.clone()),
                baked
            ),
            pinned,
            "an explicit pin must win over every runtime guess"
        );
        assert_eq!(
            resolve(None, Some(exe.clone()), Some(manifest.clone()), baked),
            walked,
            "the exe walk comes next"
        );
        assert_eq!(
            resolve(
                None,
                Some(root.join("nothing/bin/egr-test")),
                Some(manifest),
                baked
            ),
            walked,
            "cargo's run-time manifest is the second runtime anchor"
        );
        assert_eq!(
            resolve(None, Some(root.join("nothing/bin/egr-test")), None, baked),
            PathBuf::from(baked),
            "the compile-time value is the last resort"
        );        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn this_test_run_resolves_to_a_checkout() {
        // Under `cargo test` one of the runtime anchors always fires, so this
        // fails loudly if the order above ever stops resolving.
        let root = repo_root();
        // Captured unless `--nocapture`: which tree a run actually reads is
        // the fact a wrong measurement hides behind, so make it one flag away.
        eprintln!("repo_root() = {}", root.display());
        assert!(
            root.join("Cargo.toml").is_file(),
            "repo_root() resolved to {} — no workspace manifest there",
            root.display()
        );
    }
}

pub mod artifacts;
pub mod backend;
pub mod ceremony;
pub mod chunker;
pub mod commands;
pub mod config;
pub mod daemon;
pub mod embedder;
pub mod f2llm;
pub mod flags;
pub mod freshness;
pub mod infer;
pub mod judge;
pub mod limits;
pub mod models;
pub mod ortenv;
pub mod potion;
pub mod provider;
/// The wire protocol lives in its own crate: it is the only thing both the
/// client and the daemon must agree on, and it has no dependency heavier than
/// `anyhow`. `crate::proto::…` keeps resolving through this re-export.
pub use egr_proto as proto;
pub mod quick;
pub mod remote;
pub mod search;
pub mod snippet;
pub mod store;

#[cfg(test)]
mod testlock;
