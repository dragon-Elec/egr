//! The stale-socket verdict: when a refused socket node may be unlinked.
//!
//! `bind()` is the single-instance mutex (SPEC §2.1, AGENTS.md §1): a second
//! `serve` on a *live* path gets `EADDRINUSE` and exits — no lock file, no
//! PID check. But `EADDRINUSE` on a node nobody answers is ambiguous, and
//! `connect()` cannot resolve it: **ECONNREFUSED is the answer both for a
//! crash's corpse and for a daemon that has run `bind(2)` but not yet
//! `listen(2)`** — adjacent instructions in `UnixListener::bind`, yet a
//! process descheduled between them (observed 2026-11-15 with all six cores
//! pinned: two daemons LISTENing on one path string with distinct inodes,
//! ~875 MB stranded) leaves exactly that filesystem state. Unlinking on
//! refusal alone therefore races a starting daemon; the verdict needs the
//! node's **age**.
//!
//! The gate (same tools as the mutex — sockets only, no lock files, no PIDs):
//!
//! - a refused node **older** than the start grace is a corpse: confirm with
//!   a second probe 50 ms later (the original `bind()` behaviour) and reclaim;
//! - a refused node **younger** than the grace is presumed STARTING: probe
//!   until a deadline — the starter's `listen()` lands and the probe answers
//!   `Live` — and if nothing answers by then, **leave the node alone** and
//!   say so. A corpse that is merely fresh is cleaned by the *next* run,
//!   once it has aged past the grace.
//!
//! The verdict is **frozen at first sight**: the node's age at the moment
//! THIS process first saw it is what classifies it, because the question is
//! "could whatever created this node still be inside its bind→listen window
//! right now?". Re-reading the clock later would flip a slow (but live)
//! starter to "stale" — the original race with a bigger window.

use anyhow::{Context, Result};
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How young a refused socket node may be and still be a plausible starter.
/// The bind→listen window is two adjacent syscalls — microseconds unloaded —
/// but this box was observed losing 100+ ms to descheduling with six cores
/// pinned, so the grace is an order of magnitude above that and still a blink
/// for a human or a retry loop.
pub(crate) const START_GRACE: Duration = Duration::from_secs(2);

/// How long a young refused node is probed for a listener before the "still
/// starting" answer is returned. Bounded so a caller cannot hang: it matches
/// `READY_TIMEOUT` in `remote/lifecycle.rs` (the spawn path waits the same
/// 5 s for a ping).
pub(crate) const PROBE_DEADLINE: Duration = Duration::from_secs(5);

/// Probe cadence, and the gap of the old-node confirmation probe (the
/// original `bind()` double probe: two refusals 50 ms apart).
const TICK: Duration = Duration::from_millis(50);

/// What exists at a path that refused a connection.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Node {
    /// Something answered: a live daemon holds the path.
    Live,
    /// Refused, older than the grace, a socket node: a crash corpse.
    Stale,
    /// Refused but younger than the grace: presumed mid-start. Never unlink.
    Starting { age: Duration },
    /// Not a socket node: never ours to remove, whatever its age.
    NotSocket,
}

/// The verdict for a refused SOCKET node, given its age. Pure — no clock, no
/// filesystem — so the young/old branches are unit-testable without sleeps.
pub(crate) fn refused_node_verdict(age: Duration, grace: Duration) -> Node {
    if age >= grace {
        Node::Stale
    } else {
        Node::Starting { age }
    }
}

/// The gate's timings. Production uses the constants; tests shrink them via
/// `EGR_TEST_START_GRACE_MS` / `EGR_TEST_PROBE_DEADLINE_MS` (same seam style
/// as `EGR_TEST_EMBED_TIMEOUT_MS`) so the branches run in milliseconds.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Timings {
    pub grace: Duration,
    pub deadline: Duration,
}

impl Timings {
    pub(crate) fn from_env() -> Self {
        let ms = |name: &str, default: Duration| -> Duration {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(default, Duration::from_millis)
        };
        Timings {
            grace: ms("EGR_TEST_START_GRACE_MS", START_GRACE),
            deadline: ms("EGR_TEST_PROBE_DEADLINE_MS", PROBE_DEADLINE),
        }
    }
}

/// Age of a node. `ctime` is the closest std offers to a creation time — for
/// a socket node it is the moment `bind(2)` created it (the 0600 chmod that
/// follows can only push it later, i.e. more conservative); `mtime` is the
/// fallback for filesystems that report no ctime. A timestamp in the future
/// (clock skew) reads as age ZERO — the safe answer, "younger" meaning
/// "do not touch".
pub(crate) fn age_of(md: &std::fs::Metadata) -> Duration {
    let (secs, nsec) = (md.ctime() as u64, md.ctime_nsec() as u32);
    let (secs, nsec) = if secs == 0 {
        (md.mtime() as u64, md.mtime_nsec() as u32)
    } else {
        (secs, nsec)
    };
    let created = UNIX_EPOCH + Duration::new(secs, nsec);
    SystemTime::now()
        .duration_since(created)
        .unwrap_or(Duration::ZERO)
}

/// Classify a path that exists but refused a connection. Never unlinks —
/// the caller owns the removal so its message can name its own remedy.
pub(crate) fn classify(path: &Path) -> Result<Node> {
    let t = Timings::from_env();
    // The node's metadata, with the races it can lose. A probe that finds
    // nothing where EADDRINUSE said something exists is a transition in
    // flight (unlink + rebind are not atomic); it gets the SAME bounded
    // patience as the young-node probe loop — one deadline for the whole
    // classification, so a path that flickers forever resolves as
    // "starting" instead of hanging the caller.
    let deadline = Instant::now() + t.deadline;
    let md = loop {
        if Instant::now() >= deadline {
            // Never resolved to a stat'able node: this is not a corpse
            // verdict (an absent node is nobody's corpse). "Starting" is
            // the honest answer — a reshaping race IS something alive.
            return Ok(Node::Starting {
                age: Duration::ZERO,
            });
        }
        match probe(path)? {
            Probe::Live => return Ok(Node::Live),
            // `connect` answers ECONNREFUSED for ANY non-listening path,
            // socket or not; only the node's type can tell a corpse from a
            // user's file, and the type check precedes the age gate because
            // a non-socket is never a removal candidate at ANY age.
            Probe::Refused => match std::fs::symlink_metadata(path) {
                Ok(md) => break md,
                // Vanished between the probe and the stat: same transition;
                // tick and retry — the caller never unlinks on an error, so
                // patience is the safe direction.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    std::thread::sleep(TICK);
                    continue;
                }
                Err(e) => {
                    return Err(e).with_context(|| format!("stat {}", path.display()));
                }
            },
            Probe::Gone => {
                // The EADDRINUSE node was unlinked mid-classify: tick and
                // retry, bounded by the deadline above.
                std::thread::sleep(TICK);
            }
        }
    };
    if !md.file_type().is_socket() {
        return Ok(Node::NotSocket);
    }
    match refused_node_verdict(age_of(&md), t.grace) {
        Node::Stale => {
            // Old before we ever looked: nothing could still be starting on
            // it. One confirmation probe 50 ms later, so a listener that was
            // a single syscall away still gets its chance (the original
            // double-probe behaviour, unchanged).
            std::thread::sleep(TICK);
            match probe(path)? {
                Probe::Live => Ok(Node::Live),
                Probe::Refused => Ok(Node::Stale),
                // Gone after an old-age verdict: whatever held it is gone —
                // stale, the removal in `bind` will simply win any race
                // with the unlinker (remove_file with NotFound is handled).
                Probe::Gone => Ok(Node::Stale),
            }
        }
        Node::Starting { age } => {
            // Young: probe until the deadline for the starter's `listen()`
            // to land. `Live` wins the moment it does — including across a
            // Gone transition, which is exactly the bind→listen window. The
            // deadline turns the answer into "still starting" — never an
            // unlink.
            let deadline = Instant::now() + t.deadline;
            loop {
                match probe(path)? {
                    Probe::Live => return Ok(Node::Live),
                    Probe::Refused | Probe::Gone => {}
                }
                if Instant::now() >= deadline {
                    return Ok(Node::Starting { age });
                }
                std::thread::sleep(TICK);
            }
        }
        Node::Live | Node::NotSocket => unreachable!("refused_node_verdict returns Stale|Starting"),
    }
}

enum Probe {
    Live,
    Refused,
    /// Nothing at the path right now — the node was unlinked between this
    /// process's `EADDRINUSE`/first refusal and this probe (a replacing
    /// process is mid-transition: unlink and rebind are not atomic). Not an
    /// error: the loops below ride it out bounded by their deadline, because
    /// a replacement often lands milliseconds later.
    Gone,
}

fn probe(path: &Path) -> Result<Probe> {
    match UnixStream::connect(path) {
        Ok(_) => Ok(Probe::Live),
        Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => Ok(Probe::Refused),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Probe::Gone),
        Err(e) => anyhow::bail!(
            "socket {} exists but cannot be probed: {e} — remove it if no daemon is running",
            path.display()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;
    use std::path::PathBuf;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("egr-test-stale-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn set_env(grace: &str, deadline: &str) {
        // SAFETY: testlock held by every caller of this helper.
        unsafe {
            std::env::set_var("EGR_TEST_START_GRACE_MS", grace);
            std::env::set_var("EGR_TEST_PROBE_DEADLINE_MS", deadline);
        }
    }

    fn clear_env() {
        // SAFETY: same lock.
        unsafe {
            std::env::remove_var("EGR_TEST_START_GRACE_MS");
            std::env::remove_var("EGR_TEST_PROBE_DEADLINE_MS");
        }
    }

    /// The pure core of the gate: the grace boundary, and zero-grace as the
    /// explicit "gate off" setting tests use for the reclaim path.
    #[test]
    fn young_nodes_are_starting_and_old_nodes_are_stale() {
        let g = START_GRACE;
        assert!(
            matches!(
                refused_node_verdict(Duration::ZERO, g),
                Node::Starting { .. }
            ),
            "a node born this instant is presumed starting"
        );
        assert!(matches!(
            refused_node_verdict(g - Duration::from_millis(1), g),
            Node::Starting { .. }
        ));
        assert_eq!(
            refused_node_verdict(g, g),
            Node::Stale,
            "the boundary is old"
        );
        assert_eq!(
            refused_node_verdict(Duration::from_secs(3600), g),
            Node::Stale
        );
        // grace 0 disables the gate: every age is old (used by unit tests for
        // the reclaim path, where the fixture corpse is milliseconds old).
        assert_eq!(
            refused_node_verdict(Duration::ZERO, Duration::ZERO),
            Node::Stale
        );
    }

    /// A live listener answers at any age — young is presumed starting, but
    /// an ANSWER always beats the presumption.
    #[test]
    fn a_live_listener_is_live_whatever_its_age() {
        let _env = crate::testlock::env();
        set_env("60000", "1000"); // young forever, so only the answer can win
        let dir = tmp("live");
        let path = dir.join("s.sock");
        let _l = UnixListener::bind(&path).unwrap();
        assert_eq!(classify(&path).unwrap(), Node::Live);
        clear_env();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// THE RACE, in miniature: a young refused node (the exact filesystem
    /// state of a daemon between bind() and listen()) whose listener lands
    /// MID-PROBE. The gate must answer Live the moment it does — this is the
    /// 12:20 observation resolving in the starter's favour instead of
    /// killing it.
    #[test]
    fn a_starter_that_lands_mid_probe_wins() {
        let _env = crate::testlock::env();
        set_env("60000", "10000"); // young forever; the deadline never decides
        let dir = tmp("midprobe");
        let path = dir.join("s.sock");
        let l = UnixListener::bind(&path).unwrap();
        drop(l); // young corpse = the starting-daemon window, frozen
        let p = path.clone();
        let starter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            // The starter's listen() "arrives": the node is replaced by a
            // live listener at the same path.
            let _ = std::fs::remove_file(&p);
            let _l = UnixListener::bind(&p).unwrap();
            std::thread::sleep(Duration::from_secs(5));
            let _ = _l;
        });
        let got = classify(&path).unwrap();
        assert_eq!(got, Node::Live, "a landed listener must beat the deadline");
        starter.join().unwrap();
        clear_env();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A young corpse that nothing claims by the deadline: "still starting",
    /// and the node is still there — classify never removes, and the caller
    /// must not either.
    #[test]
    fn a_young_corpse_is_starting_and_survives_the_deadline() {
        let _env = crate::testlock::env();
        set_env("2000", "300"); // production grace, tiny deadline
        let dir = tmp("young");
        let path = dir.join("s.sock");
        let l = UnixListener::bind(&path).unwrap();
        drop(l);
        match classify(&path).unwrap() {
            Node::Starting { age } => assert!(
                age < Duration::from_secs(2),
                "the age must be the frozen first-sight age"
            ),
            other => panic!("a fresh corpse must be presumed starting, got {other:?}"),
        }
        assert!(path.exists(), "the node must not have been touched");
        clear_env();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An old corpse is stale as before — the crash-recovery contract is
    /// preserved, just behind the gate (grace 0 = gate off for the fixture).
    #[test]
    fn an_aged_corpse_is_stale() {
        let _env = crate::testlock::env();
        set_env("0", "1000");
        let dir = tmp("old");
        let path = dir.join("s.sock");
        let l = UnixListener::bind(&path).unwrap();
        drop(l);
        assert_eq!(classify(&path).unwrap(), Node::Stale);
        clear_env();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A young non-socket is a non-socket: the type check precedes the age
    /// gate, so a user's file is never relabelled "a daemon is starting"
    /// (nor removed).
    #[test]
    fn a_young_regular_file_is_not_a_socket_at_any_age() {
        let _env = crate::testlock::env();
        set_env("60000", "1000");
        let dir = tmp("file");
        let path = dir.join("notes.txt");
        std::fs::write(&path, b"not a socket").unwrap();
        assert_eq!(classify(&path).unwrap(), Node::NotSocket);
        assert_eq!(std::fs::read(&path).unwrap(), b"not a socket");
        clear_env();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
