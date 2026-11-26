//! Unix-socket path resolution and filesystem modes for `egr serve`
//! (SPEC §7.0).
//!
//! **Where the socket lives, and why that is not index state.** SPEC §2.7 says
//! a read never creates state in the *index* — no `<root>/egr/` on a failed
//! search. A daemon socket is *process* state: it names a live process, not a
//! corpus, and it vanishes when that process does. It lives under
//! `$XDG_RUNTIME_DIR` (the OS's designated per-user runtime area, cleared at
//! logout) or a per-uid directory in `/tmp`, never under a root the user asked
//! us to read. `egr search` can therefore create a socket directory without
//! violating §2.7, and this module is the only place that may do so.
//!
//! Path shape: `<dir>/daemon.sock` — ONE FIXED NAME, with no model id and no
//! runtime in it (2026-11-20, multi-model daemon).
//!
//! **Why the name lost its `model_id` (this is the AGENTS.md `socket_key`
//! defect, fixed here).** The name used to be `<sanitized model_id>.sock` plus
//! a `_burn` runtime suffix, which made the *client's* idea of the model the
//! key to finding the daemon. `connect_or_spawn` and `run_foreground` computed
//! the suffixed key; `status_json`, `stop` and `detach` did not. That let
//! `serve --detach` hand a child an unsuffixed path, so the child bound the
//! ORT-named socket while serving burn vectors.
//!
//! A single daemon now holds MANY models across BOTH runtimes, so a per-model
//! or per-runtime name is not merely buggy — it is obsolete: one socket cannot
//! be named after one of the things it serves. Deleting the parameter from
//! [`resolve`] is the fix rather than a style choice: every caller computes the
//! same string by construction, so the five sites cannot drift and a sixth
//! cannot re-introduce the defect. `model_id` still travels in the protocol,
//! where the daemon checks it per request and refuses an unknown one loudly.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// The daemon socket's filename. One fixed name for every model and runtime.
///
/// A constant rather than a parameter on purpose — see the module docs. Tests
/// and `status` name the file through [`default_name`] so the literal exists in
/// exactly one place.
const SOCKET_NAME: &str = "daemon.sock";

/// The socket's basename, for callers that must report or match it without
/// resolving a full path (`status`, the fleet scan, tests).
pub(crate) fn default_name() -> &'static str {
    SOCKET_NAME
}

/// Effective uid, for the `/tmp` fallback directory. `geteuid` is the one
/// libc call needed and std exposes no equivalent (std links libc already, so
/// this adds no dependency).
pub(crate) fn uid() -> u32 {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: `geteuid` is async-signal-safe, has no preconditions, and cannot
    // fail (POSIX). No pointer crosses the boundary.
    unsafe { geteuid() }
}

fn tmp_dir() -> PathBuf {
    PathBuf::from(format!("/tmp/egr-{}", uid()))
}

/// `$XDG_STATE_HOME/egr`, else `~/.local/state/egr`, else `/tmp/egr-<uid>`.
/// Used for `serve.log` (a detached daemon cannot write to a terminal that has
/// gone away) and nothing else.
fn state_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("XDG_STATE_HOME").map(PathBuf::from) {
        return p.join("egr");
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        return home.join(".local").join("state").join("egr");
    }
    tmp_dir()
}

/// Create a directory we own, mode 0700.
///
/// Two call sites need different trust rules, and conflating them would either
/// reject `/tmp` (which is 1777) or accept a world-writable leaf:
///
/// - `owned = true` (the leaf under `$XDG_RUNTIME_DIR`, the `/tmp/egr-<uid>`
///   fallback, the log directory): the directory *is* the security boundary,
///   so an existing one must be 0700 and ours. A group/world-accessible `egr`
///   directory would let another user pre-create the socket path we inherit.
/// - `owned = false` (the parent of an explicit `--socket`): the user chose the
///   location; we only refuse the rebind attack — a directory writable by
///   others *without* the sticky bit lets a stranger unlink our socket and
///   impersonate it. `/tmp` (1777, sticky) is therefore fine, a shared 0770
///   directory is not.
///
/// The socket itself is always 0600 (`restrict_socket`), so even a loose parent
/// cannot grant another user a connection; the parent rule protects the *name*.
fn ensure_dir(dir: &Path, owned: bool) -> Result<()> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    if dir.is_dir() {
        let md = std::fs::metadata(dir)?;
        let mode = md.mode() & 0o777;
        if owned {
            anyhow::ensure!(
                mode & 0o077 == 0,
                "{} exists with mode {mode:o}; refusing to use a group/world-accessible \
                 socket directory — remove it or set XDG_RUNTIME_DIR",
                dir.display()
            );
            anyhow::ensure!(
                md.uid() == uid(),
                "{} is owned by uid {} — refusing to use it",
                dir.display(),
                md.uid()
            );
        } else {
            // An explicit `--socket` is the user's choice, so a loose parent is
            // a WARNING, not a refusal: it lets a group member unlink and
            // replace our node (an impostor could then answer the client with
            // wrong vectors). Refusing would break legitimate paths under a
            // shared `/tmp/pid-dir`; the socket node is still 0600 and the
            // warning names the risk. The `/tmp` shape — sticky — is safe and
            // silent.
            let sticky = md.mode() & 0o1000 != 0;
            if mode & 0o022 != 0 && !sticky {
                eprintln!(
                    "warning: socket directory {} is writable by group/others and not \
                     sticky — another user could replace the socket there",
                    dir.display()
                );
            }
        }
        return Ok(());
    }
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true).mode(0o700);
    b.create(dir)
        .with_context(|| format!("create socket directory {}", dir.display()))?;
    // Created directories are always private: the `owned=false` warning path
    // above concerns a directory the user already chose, not one we make.
    // `recursive` applies `mode` to every directory it creates, but an existing
    // ancestor plus a restrictive umask can still leave the leaf tighter — set
    // it explicitly so the next run's check is deterministic.
    std::fs::set_permissions(dir, PermissionsExt::from_mode(0o700))
        .with_context(|| format!("chmod 0700 {}", dir.display()))?;
    Ok(())
}

/// Resolve the daemon socket path (SPEC §7.0):
///   1. an explicit `--socket PATH` wins outright;
///   2. `$XDG_RUNTIME_DIR/egr/daemon.sock` when `XDG_RUNTIME_DIR` is usable;
///   3. `/tmp/egr-<uid>/daemon.sock` otherwise.
///
/// Resolution is shared by the daemon and every client: a client that picked a
/// different directory than the daemon would spawn a second daemon. The one
/// rule both sides obey is this function, and it takes no model id — see the
/// module docs for why that parameter was the `socket_key` defect.
pub(crate) fn resolve(explicit: Option<&Path>) -> Result<PathBuf> {
    let name = default_name();
    if let Some(p) = explicit {
        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            ensure_dir(parent, false)?;
        }
        return Ok(p.to_path_buf());
    }
    if let Some(rt) = std::env::var_os("XDG_RUNTIME_DIR") {
        let dir = PathBuf::from(&rt).join("egr");
        match ensure_dir(&dir, true) {
            Ok(()) => return Ok(dir.join(name)),
            Err(e) => {
                // Spec: use XDG_RUNTIME_DIR "if set and writable". Falling back
                // is correct; doing it silently is not.
                eprintln!(
                    "warning: XDG_RUNTIME_DIR={} unusable ({e:#}); using /tmp",
                    PathBuf::from(&rt).display()
                );
            }
        }
    }
    let dir = tmp_dir();
    ensure_dir(&dir, true)?;
    Ok(dir.join(name))
}

/// Socket-dir candidates for the fleet scan (`status --fleet`, `serve
/// --stop --all`): the daemon's two default homes (SPEC §7.0) —
/// `$XDG_RUNTIME_DIR/egr` when set AND `/tmp/egr-<uid>` — both, because a
/// daemon lives in whichever dir its *parent* process resolved, not in
/// whichever this one would. `EGR_TEST_FLEET_DIRS` (colon-separated)
/// REPLACES the list for tests, the way `EGR_SOCKET` replaces resolution:
/// the real `/tmp/egr-<uid>` can hold a developer's live daemon that a
/// test must never list — and that `--stop --all` must never stop.
///
/// Read-only by construction: unlike [`resolve`], this never creates a
/// directory — the fleet scan is a read and must stay one (SPEC §2.7).
pub(crate) fn fleet_dirs() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let mut add = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    match std::env::var("EGR_TEST_FLEET_DIRS") {
        Ok(list) if !list.trim().is_empty() => {
            for d in list.split(':') {
                if !d.is_empty() {
                    add(PathBuf::from(d));
                }
            }
        }
        _ => {
            if let Some(rt) = std::env::var_os("XDG_RUNTIME_DIR") {
                add(PathBuf::from(rt).join("egr"));
            }
            add(tmp_dir());
        }
    }
    out
}

/// `serve.log` for a detached daemon (SPEC §7.0: stdio must go somewhere
/// durable, never to a terminal that may be gone). Falls back to `/tmp` when
/// the state directory is unusable — a daemon that cannot log must still be
/// able to start, because the log is diagnostics, not a dependency.
pub(crate) fn log_path() -> Result<PathBuf> {
    let dir = state_dir();
    match ensure_dir(&dir, true) {
        Ok(()) => Ok(dir.join("serve.log")),
        Err(e) => {
            eprintln!("warning: state dir unusable ({e:#}); logging to /tmp");
            let dir = tmp_dir();
            ensure_dir(&dir, true)?;
            Ok(dir.join("serve.log"))
        }
    }
}

/// Restrict a bound socket to its owner. `UnixListener::bind` creates the node
/// with `0777 & !umask`; every local user could otherwise connect and request
/// embeddings, and a socket is a capability. 0600 is the spec's requirement and
/// the only sensible one for a per-user service.
pub(crate) fn restrict_socket(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, PermissionsExt::from_mode(0o600))
        .with_context(|| format!("chmod 0600 {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One name for every model and runtime — the property that makes the five
    /// `socket::resolve` call sites coherent by construction (AGENTS.md
    /// `socket_key` defect). A model id must not be able to move the path.
    #[test]
    fn one_socket_name_for_every_model_and_runtime() {
        // The private runtime is what keeps `resolve(None)` off the developer's
        // socket: the old body called it directly and then REMOVED the parent
        // directory, which on a real box is $XDG_RUNTIME_DIR/egr.
        let _env = crate::testlock::env();
        let rt = crate::testlock::PrivateRuntime::install("socket-name");
        assert_eq!(default_name(), "daemon.sock");
        // `resolve` takes no model id at all, so two different models cannot
        // disagree about the path even in principle.
        let a = resolve(None).unwrap();
        let b = resolve(None).unwrap();
        assert_eq!(a, b, "resolution must be deterministic");
        assert_eq!(a.file_name().unwrap().to_str().unwrap(), "daemon.sock");
        assert!(
            a.starts_with(rt.dir()),
            "resolution must follow XDG_RUNTIME_DIR, which the private runtime owns: {}",
            a.display()
        );
    }

    /// An explicit `--socket` still wins outright and is used verbatim — this is
    /// the escape hatch for a second, deliberately separate daemon.
    #[test]
    fn explicit_socket_path_wins_verbatim() {
        let tmp = std::env::temp_dir();
        let explicit = tmp.join(format!("egr-test-sock-{}/x.sock", std::process::id()));
        let path = resolve(Some(&explicit)).unwrap();
        assert_eq!(path, explicit);
        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// 0700 directories, 0600 sockets: a socket is a capability, not a file.
    #[test]
    fn private_directory_and_socket_modes() {
        use std::os::unix::fs::MetadataExt;
        let base = std::env::temp_dir().join(format!("egr-test-sockmode-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let dir = base.join("rt/egr");
        ensure_dir(&dir, true).unwrap();
        assert_eq!(std::fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);

        let sock = dir.join("m.sock");
        let l = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        restrict_socket(&sock).unwrap();
        let md = std::fs::metadata(&sock).unwrap();
        assert_eq!(md.mode() & 0o777, 0o600);
        assert_eq!(md.uid(), uid());
        drop(l);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_group_writable_owned_directory_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("egr-test-sockpub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, PermissionsExt::from_mode(0o777)).unwrap();
        let err = ensure_dir(&dir, true).unwrap_err().to_string();
        assert!(err.contains("group/world-accessible"), "{err}");

        // An explicit `--socket` parent is the user's choice: a loose one gets
        // a warning (the node is still 0600), never a refusal.
        std::fs::set_permissions(&dir, PermissionsExt::from_mode(0o0775)).unwrap();
        assert!(ensure_dir(&dir, false).is_ok());
        std::fs::set_permissions(&dir, PermissionsExt::from_mode(0o1777)).unwrap();
        assert!(ensure_dir(&dir, false).is_ok(), "the /tmp shape is silent");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
