//! Where the daemon binary is: `egr-gpu`, a separate executable because it is
//! the only artifact that links burn/CubeCL (docs/ARCH-BUILD.md).
//!
//! Two callers, one answer:
//!   - `remote::lifecycle::spawn` starts it as `egr-gpu serve …`;
//!   - `main.rs` EXECS it for `egr serve` and `--check-burn`, forwarding argv.
//!
//! `current_exe()` used to be the spawn target, which worked while the front
//! end linked the GPU family and became a fork bomb the moment `egr serve`
//! turned into an exec of `egr-gpu` (child `egr` → exec `egr` → …). The path is
//! therefore resolved ONCE, here, and both callers ask this module.

use anyhow::{Context, Result};
use std::path::PathBuf;

/// The binary's name, without `EXE_SUFFIX`.
pub const BIN_NAME: &str = "egr-gpu";

/// How far up from this executable to look for the sibling binary. Unit tests
/// sit five levels below the profile dir (`build/<crate>/<hash>/out/<bin>`).
const ANCESTOR_DEPTH: usize = 6;

/// Override for packagers and tests that place the binary elsewhere.
pub const ENV_BIN: &str = "EGR_GPU_BIN";

/// The `egr-gpu` executable.
///
/// The daemon binary, STRICTLY: an override that is not a file is an error.
///
/// Used for the daemon spawn. A misconfigured `EGR_GPU_BIN` is the user's own
/// setting, and quietly running a different binary while they believe they set
/// one is the class of silent repair this repo bans — so this path refuses.
pub fn path() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os(ENV_BIN) {
        let p = PathBuf::from(p);
        anyhow::ensure!(
            p.is_file(),
            "{ENV_BIN}={} is not a file — point it at the `{BIN_NAME}` binary",
            p.display()
        );
        return Ok(p);
    }
    sibling_or_err()
}

/// The daemon binary for the ONE-SHOT fallback: LENIENT about a broken
/// override.
///
/// The one-shot child replaced the in-process judge load, and that load never
/// consulted `EGR_GPU_BIN` at all. So the last resort must not be defeated by a
/// typo in it: an unusable override gets one stderr line and the sibling binary
/// is used, which keeps `quick` answering. The daemon path ([`path`]) reports
/// the same misconfiguration strictly, so nothing is swallowed — the user sees
/// the note on every run until the override is fixed.
pub fn path_fallback() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os(ENV_BIN) {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
        if let Ok(sibling) = sibling_or_err() {
            if !crate::commands::quiet() {
                eprintln!(
                    "judge: {ENV_BIN}={} is not a file — using {} for the one-shot scorer",
                    p.display(),
                    sibling.display()
                );
            }
            return Ok(sibling);
        }
        anyhow::bail!(
            "{ENV_BIN}={} is not a file, and no `{BIN_NAME}` sits beside this binary",
            p.display()
        );
    }
    sibling_or_err()
}

/// Resolution order for both: the sibling of this executable, then each ancestor
/// directory up to the cargo profile root.
///
/// The walk covers every layout cargo produces: a shipped or release binary sits
/// beside `egr-gpu`; an integration test sits in `target/<profile>/deps/`; and a
/// UNIT test sits in `target/<profile>/build/<crate>/<hash>/out/`, five levels
/// below the profile dir. The first two are one and two hops from the profile
/// root, the third is five, so the bound is 6 — deeper than any cargo layout and
/// still finite, because an unbounded walk to `/` would find some unrelated
/// `egr-gpu` on a dev box and run it.
fn sibling_or_err() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("resolve this binary's path")?;
    let name = format!("{BIN_NAME}{}", std::env::consts::EXE_SUFFIX);
    let candidates: Vec<PathBuf> = exe
        .ancestors()
        .skip(1)
        .take(ANCESTOR_DEPTH)
        .map(|dir| dir.join(&name))
        .collect();
    if let Some(found) = candidates.iter().find(|p| p.is_file()) {
        return Ok(found.clone());
    }
    let tried: Vec<String> = candidates
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    // Named refusal, with the command that fixes it: a missing daemon binary is
    // a broken install, and "No such file or directory" from a spawn three
    // layers down tells the user nothing (constraint 6).
    anyhow::bail!(
        "the daemon binary `{BIN_NAME}` was not found (tried {}), so `serve` and the \
         judge's one-shot fallback cannot run — build it with `cargo build -p egr-gpu`, \
         or set {ENV_BIN} to its path",
        tried.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wrong `EGR_GPU_BIN` is refused by name, never spawned blindly: the
    /// hint has to name the variable, or the operator cannot tell which of the
    /// two resolution paths failed.
    #[test]
    fn a_bad_override_is_named() {
        // Writer lock: this test sets an `EGR_*` variable (testlock's rule).
        let _guard = crate::testlock::env();
        // SAFETY: single-threaded inside the lock; nothing else reads it here.
        unsafe { std::env::set_var(ENV_BIN, "/nonexistent/egr-gpu") };
        let err = path().expect_err("a missing override must fail");
        unsafe { std::env::remove_var(ENV_BIN) };
        let msg = format!("{err:#}");
        assert!(msg.contains(ENV_BIN), "must name the variable: {msg}");
    }
}
