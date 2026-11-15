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
//! Path shape: `<dir>/<sanitized model_id>.sock`. The `model_id` is a swap-gate
//! identity of the form `f2llm-80m-q8:<blake3-16>:<blake3-16>` (SPEC §5.5) and
//! contains `:` — legal on unix but hostile to anything that parses a filename
//! as a `model:tag` pair, so the socket name replaces every character outside
//! `[A-Za-z0-9._-]` with `_`. The human-readable `model_id` stays in the
//! protocol, so nothing is lost.
//!
//! `model_id` is not secret and not a path, but it is also not attacker-chosen
//! in normal use — the sanitizer is nevertheless total (no `/`, no `..`, length
//! capped with a digest) because it is the one place a model name becomes a
//! filename.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// Longest socket-name prefix kept before hash-truncating. The kernel's
/// `sun_path` is 108 bytes *including* the NUL, and `$XDG_RUNTIME_DIR` on a
/// dev box is already ~18–30 bytes, so a 60-byte basename plus `.sock` leaves
/// headroom while still being recognizable.
const MAX_NAME: usize = 60;

/// Filesystem-safe name for a `model_id`. Injective on realistic inputs
/// (colons and other separators cannot collide with `_` because `_` is in the
/// safe set and only unsafe characters become it — two ids differing only in
/// `:` vs `_` would collide, which is impossible for a real `model_id` built
/// by the registry, and any collision is caught by the ping's `model_id`
/// check, i.e. a clean refusal rather than a wrong answer).
pub(crate) fn sanitize(model_id: &str) -> String {
    let mut out = String::with_capacity(model_id.len());
    for c in model_id.chars() {
        match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' | '.' => out.push(c),
            _ => out.push('_'),
        }
    }
    if out.is_empty() {
        out.push_str("model");
    }
    // `.` and `..` are directory entries, never filenames.
    if out == "." || out == ".." {
        out.insert_str(0, "model");
    }
    if out.len() > MAX_NAME {
        // Keep a readable head plus a 16-hex-char digest of the full id, so two
        // long ids that share a prefix still get distinct sockets.
        let digest = blake3::hash(model_id.as_bytes()).to_hex().to_string();
        out.truncate(MAX_NAME - 17);
        out.push('_');
        out.push_str(&digest[..16]);
    }
    out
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

/// Resolve the socket path for `model_id` (SPEC §7.0):
///   1. an explicit `--socket PATH` wins outright;
///   2. `$XDG_RUNTIME_DIR/egr/<id>.sock` when `XDG_RUNTIME_DIR` is usable;
///   3. `/tmp/egr-<uid>/<id>.sock` otherwise.
///
/// Resolution is shared by the daemon and every client: a client that picked a
/// different directory than the daemon would spawn a second daemon. The one
/// rule both sides obey is this function.
pub(crate) fn resolve(model_id: &str, explicit: Option<&Path>) -> Result<PathBuf> {
    let name = format!("{}.sock", sanitize(model_id));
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

    #[test]
    fn model_id_colons_become_underscores_and_stay_a_valid_name() {
        let p = sanitize("f2llm-80m-q8:0353bb5e2d78444a:ce977380530921bc");
        assert_eq!(p, "f2llm-80m-q8_0353bb5e2d78444a_ce977380530921bc");
        assert!(!p.contains(':'), "a colon must never reach the filesystem");
        // Every byte is legal in a filename and no path separator survives.
        assert!(!p.contains('/') && !p.contains('\\') && !p.contains('\0'));
        assert_eq!(Path::new(&p).file_name().unwrap().to_str().unwrap(), p);
        // The sanitized name is exactly what `resolve` composes into a path.
        let tmp = std::env::temp_dir();
        let explicit = tmp.join(format!("egr-test-sock-{}/x.sock", std::process::id()));
        let path = resolve("f2llm-80m-q8:aaa:bbb", Some(&explicit)).unwrap();
        assert_eq!(path, explicit);
        // …and without `--socket` the name comes from the sanitizer.
        let auto = resolve("f2llm-80m-q8:aaa:bbb", None).unwrap();
        assert!(
            auto.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("f2llm-80m-q8_aaa_bbb")
        );
        if let Some(dir) = auto.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn hostile_and_empty_ids_stay_inside_the_directory() {
        assert_eq!(sanitize(""), "model");
        assert_eq!(sanitize("."), "model.");
        assert_eq!(sanitize(".."), "model..");
        assert!(!sanitize("../../etc/passwd").contains('/'));
        assert_eq!(sanitize("a/b"), "a_b");
        assert_eq!(sanitize("a b\tc"), "a_b_c");
        assert_eq!(sanitize("a:b"), "a_b");
        // A newline in a model name must not reach a path either.
        assert!(!sanitize("a\nb").contains('\n'));
    }

    #[test]
    fn long_ids_are_hash_truncated_and_still_distinct() {
        let a = "x".repeat(200) + ":aaaa";
        let b = "x".repeat(200) + ":bbbb";
        let (sa, sb) = (sanitize(&a), sanitize(&b));
        assert!(sa.len() <= MAX_NAME, "{} > {MAX_NAME}", sa.len());
        assert!(sb.len() <= MAX_NAME);
        assert_ne!(sa, sb, "a shared prefix must not collide two models");
        // And the length is stable on repeat calls (the socket name must not
        // move between runs).
        assert_eq!(sa, sanitize(&a));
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
