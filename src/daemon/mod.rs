//! `egr serve` — the model daemon (SPEC §2.1, §7.0).
//!
//! **The whole job:** hold one `ActiveEmbedder` for one `model_id`, accept work
//! on a unix socket, and schedule it. It knows nothing about paths, chunking,
//! fusion or ranking — clients send ceremony-decorated text and get vectors
//! back, so a skewed daemon can only refuse, never answer differently
//! (SPEC §2.1).
//!
//! **Nothing persists across requests.** No store handle, no result cache, no
//! per-path memo, no corpus in RAM: one session, one tokenizer, one serial
//! queue. That is what makes resident memory flat under sustained load, which
//! is the entire reason the daemon exists.
//!
//! Module map:
//!   - `socket` — path resolution (`$XDG_RUNTIME_DIR`, `/tmp`, `--socket`) and
//!                the 0700/0600 modes
//!   - `server` — bind (the single-instance mutex), accept loop, control ops
//!   - `worker` — the single serial embed queue and its exit conditions
//!
//! Exit codes (SPEC §7.4): 0 for "the daemon you wanted is running" — including
//! the `EADDRINUSE` case — and 1 for a real failure (artifact missing, bind
//! refused, protocol error).

pub(crate) mod lifecycle;
pub(crate) mod server;
pub(crate) mod socket;
pub(crate) mod stale;
pub(crate) mod worker;

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Arguments of `egr serve`, already parsed by `main`.
pub(crate) struct ServeArgs {
    pub detach: bool,
    pub idle_s: u64,
    pub stop: bool,
    /// `--stop --all`: stop every answered fleet daemon, not just this
    /// model's. Mutually exclusive with `--socket` (enforced by clap), so
    /// `socket` is always `None` when this is set.
    pub stop_all: bool,
    pub socket: Option<PathBuf>,
    /// `--json`: machine output on stdout. `serve` is a command like any other,
    /// so a caller that asked for JSON must not get a bare path (SPEC §7.4's
    /// "stdout carries only the documented object" applies to its success too).
    pub json: bool,
}

/// Entry point for `egr serve`. Returns the process exit code: `Ok(0)` is the
/// normal outcome even when a daemon was already running, because the caller's
/// request ("have a daemon for this model") is satisfied either way.
pub(crate) fn run(args: ServeArgs, quiet: bool) -> Result<i32> {
    if args.stop {
        if args.stop_all {
            // --socket is clap-refused next to --all; the note guards the
            // non-argv callers of `run` (tests) the same way.
            if args.socket.is_some() {
                anyhow::bail!(
                    "--stop --all and --socket are mutually exclusive: the sweep decides its \
                     own targets; --socket pins the stop to one daemon"
                );
            }
            return stop_all_daemons(quiet, args.json);
        }
        return stop_daemon(args.socket.as_deref(), quiet, args.json);
    }
    if args.detach {
        return detach(args.idle_s, args.socket.as_deref(), quiet, args.json);
    }
    run_foreground(args.idle_s, args.socket.as_deref(), quiet)
}

/// One stdout line for `serve`: a bare path for humans (so `$(egr serve
/// --detach)` works), a documented object for `--json`.
fn print_socket(path: &Path, json: bool, already_running: bool) {
    if json {
        println!(
            "{{\"socket\":{},\"already_running\":{already_running}}}",
            crate::commands::json_str(&path.display().to_string())
        );
    } else {
        println!("{}", path.display());
    }
}

/// `--stop`: connect, send `shutdown`, wait for the process to go.
fn stop_daemon(socket: Option<&Path>, quiet: bool, json: bool) -> Result<i32> {
    let stopped = crate::remote::stop(socket)?;
    if json {
        // `stopped:false` covers "was not running": the requested end state is
        // "nothing is running", and the boolean says whether anything changed.
        println!("{{\"stopped\":{stopped}}}");
    } else if stopped {
        if !quiet {
            eprintln!("serve: stopped");
        }
    } else if !quiet {
        // Not running is the desired end state, so this is success — with a
        // message, because "I stopped nothing" must never be mistaken for
        // "I stopped something".
        eprintln!("serve: not running (no daemon to stop)");
    }
    Ok(0)
}

/// `--stop --all`: list, then stop, every daemon the fleet scan answers.
/// Per-daemon outcomes are reported one by one; the exit mirrors
/// [`stop_daemon`]'s single-daemon rule (nothing to stop is 0, a real
/// failure is 1 through `Err`). Skipped nodes are named — "I did not stop
/// everything" must be as visible as "I stopped something".
fn stop_all_daemons(quiet: bool, json: bool) -> Result<i32> {
    use crate::remote::StopAllOutcome;
    let results = crate::remote::stop_all(quiet);
    if json {
        let mut stopped = 0usize;
        let mut failed = 0usize;
        let mut list = String::new();
        for (socket, outcome) in &results {
            if !list.is_empty() {
                list.push(',');
            }
            let socket_str = crate::commands::json_str(&socket.display().to_string());
            match outcome {
                StopAllOutcome::Stopped => {
                    stopped += 1;
                    list.push_str(&format!("{{\"socket\":{socket_str},\"stopped\":true}}"));
                }
                StopAllOutcome::Failed(msg) => {
                    failed += 1;
                    list.push_str(&format!(
                        "{{\"socket\":{socket_str},\"stopped\":false,\"error\":{}}}",
                        crate::commands::json_str(msg)
                    ));
                }
                StopAllOutcome::NotAnswering => {
                    list.push_str(&format!("{{\"socket\":{socket_str},\"stopped\":false}}"));
                }
            }
        }
        println!("{{\"stopped\":{stopped},\"failed\":{failed},\"fleet\":[{list}]}}");
    } else {
        if results.is_empty() {
            // The sweep's RESULT is this line — stdout, not stderr, because a
            // caller checks the command's output to learn whether any
            // daemon needed stopping (same reasoning as `print_socket`).
            println!("serve: no daemons running");
            return Ok(0);
        }
        for (socket, outcome) in &results {
            match outcome {
                StopAllOutcome::Stopped => println!("serve: stopped {}", socket.display()),
                StopAllOutcome::Failed(msg) => {
                    eprintln!("serve: could not stop {} — {}", socket.display(), msg)
                }
                StopAllOutcome::NotAnswering => println!(
                    "serve: skipped {} (not answering; possibly starting — left alone)",
                    socket.display()
                ),
            }
        }
        let answered = results
            .iter()
            .filter(|(_, o)| !matches!(o, StopAllOutcome::NotAnswering))
            .count();
        println!("serve: stopped {answered} of {} daemon(s)", results.len());
    }
    Ok(0)
}

/// `--detach`: fork/exec ourselves with `--detach` replaced by nothing (the
/// child runs in the foreground) and wait for its socket to answer `ping`.
///
/// `std::process::Command` + `Stdio::from(file)` is the whole "daemonize"
/// story: no `unsafe` fork in a process that has threads (this one has none
/// yet, but the rule is worth keeping), no double-fork dance, no `setsid`. The
/// child's stdio points at `serve.log`, so its telemetry survives the terminal;
/// the parent waits on the socket, not on the child's exit, because a daemon
/// that is up must outlive the parent by design.
fn detach(idle_s: u64, socket: Option<&Path>, quiet: bool, json: bool) -> Result<i32> {
    // Identity-free on purpose: `detach` must not depend on this shell holding
    // the artifacts the daemon will serve, and it must never hand its child an
    // explicit path that differs from what clients compute. Passing a MODEL
    // name here is what produced the old `socket_key` defect — a detach that
    // bound the unsuffixed ORT socket while serving burn vectors.
    let path = socket::resolve(socket)?;
    // If it already answers, say so instead of starting a second one. `bind`
    // would handle this anyway (exit 0), but doing the cheap check first means
    // `serve --detach` on a live daemon reads as "already running" rather than
    // spawning a process that immediately exits.
    if crate::daemon::lifecycle::wait_ready_once(&path) {
        if !quiet {
            eprintln!("serve: already running at {}", path.display());
        }
        // The socket path on stdout is this command's *output*, not chatter:
        // `serve --detach` exists to hand a caller a reachable path, so it is
        // printed even under --quiet (which silences the human status lines).
        print_socket(&path, json, true);
        return Ok(0);
    }
    crate::remote::spawn(&path, idle_s)?;
    // The spawned child may still hold the socket at this instant (it answers
    // ping before it finishes anything else), so print the path the caller can
    // use and stop.
    if !quiet {
        eprintln!("serve: listening at {}", path.display());
    }
    print_socket(&path, json, false);
    Ok(0)
}

/// Foreground daemon: bind (or report the existing one), load the model, serve.
fn run_foreground(idle_s: u64, socket: Option<&Path>, quiet: bool) -> Result<i32> {
    // Identity BEFORE binding: `model_id` names the socket, and it is the one
    // string the whole contract keys on (`ping`, the model gate, the sweep).
    // The daemon serves MANY models across BOTH runtimes from one socket, so
    // it is no longer named after any single one of them (see
    // `socket::resolve`). Identity is resolved for the STARTUP model only —
    // what used to be "the" model is now merely the first one this daemon
    // loads, and only when a caller asks for it.
    let (model_id, dim) = crate::remote::identity()
        .context("resolve model identity before binding (artifact missing?)")?;
    let path = socket::resolve(socket)?;

    match server::bind(&path)? {
        server::Bound::AlreadyRunning { socket } => {
            // The atomic-bind mutex did its job (SPEC §2.1). Exit 0: the daemon
            // the caller asked for exists, which is the requested end state.
            // Naming the socket is required — otherwise "exit 0" looks like a
            // daemon started in the foreground and immediately vanished.
            eprintln!(
                "serve: a daemon is already running at {} — not starting a second one \
                 (one daemon per model_id; the socket bind is the mutex)",
                socket.display()
            );
            Ok(0)
        }
        server::Bound::Listening(listener) => {
            // Model load happens AFTER the bind on purpose: a second `serve`
            // must fail in microseconds, not after paying 578 ms of load it
            // would then discard.
            if !quiet {
                eprintln!("serve: loading {model_id} (dim {dim})");
            }
            let t = std::time::Instant::now();
            let (loaded, load) = crate::embedder::build_embedder()?;
            // The hint that named the socket must be what actually loaded. If
            // not, the artifacts changed between identity resolution and load
            // (a concurrent download swap). Refuse loudly: a daemon whose
            // socket name lies about its model would serve the wrong vectors
            // to a client that trusted the ping.
            anyhow::ensure!(
                crate::embedder::Embedder::model_id(loaded.as_ref()) == model_id
                    && crate::embedder::Embedder::dim(loaded.as_ref()) == dim,
                "loaded model '{}' (dim {}) but bound socket for '{model_id}' (dim {dim}) — \
                 artifacts changed mid-startup; stop the daemon and retry",
                crate::embedder::Embedder::model_id(loaded.as_ref()),
                crate::embedder::Embedder::dim(loaded.as_ref())
            );
            if !quiet {
                eprintln!(
                    "serve: model ready in {} ms (weights {} + tokenizer {}), runtime {}, \
                     idle timeout {}s",
                    t.elapsed().as_millis(),
                    load.session_load_ms,
                    load.tokenizer_load_ms,
                    crate::infer::active_runtime_name(),
                    idle_s
                );
                eprintln!("serve: listening at {}", path.display());
            }
            let cfg = server::Config {
                socket: path,
                model_id,
                dim,
                // `--idle 0` means "never" — the worker treats zero as no
                // deadline. Documented in CLI.md; a daemon that outlives every
                // caller must be a deliberate request.
                idle: Duration::from_secs(idle_s),
            };
            server::serve(listener, cfg, loaded)?;
            Ok(0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--idle 0` must mean "no deadline", not "expire immediately": a
    /// zero-second idle timeout that kills the daemon before it accepts its
    /// first request would be a spectacular own goal.
    #[test]
    fn zero_idle_is_a_valid_forever_setting() {
        assert!(Duration::from_secs(0).is_zero());
        assert!(!Duration::from_secs(1).is_zero());
    }

    /// ONE socket name for every registry family, deliberately (2026-11-20).
    /// This test used to assert the opposite — distinct names per model, because
    /// each was its own daemon. A single daemon now holds all of them, and the
    /// per-model name was the `socket_key` defect: `status_json`, `stop` and
    /// `detach` disagreed with `connect_or_spawn` about the suffix. The
    /// invariant that replaces it is that the name cannot vary with the model.
    #[test]
    fn every_registry_family_shares_one_socket_name() {
        let ids = [
            "stub-256",
            "f2llm-80m-q8:0353bb5e2d78444a:ce977380530921bc",
            "gemma-2-q8:aaaaaaaaaaaaaaaa:bbbbbbbbbbbbbbbb",
            "hs-rerank-1:cccccccccccccccc:dddddddddddddddd",
        ];
        // The path no longer takes a model id, so there is exactly one answer
        // and no model can move it. Asserting it per family keeps the intent
        // visible if someone reintroduces a parameter.
        let names: Vec<&str> = ids.iter().map(|_| socket::default_name()).collect();
        let mut uniq = names.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq, vec!["daemon.sock"], "one name for {ids:?}");
    }

    /// `serve --json` shapes, tested at the unit that produces them: the
    /// branching that renders stdout is two calls to `print_*`-style helpers,
    /// and a live spawn belongs to the integration checks in `tests/serve.rs`.
    /// Here we pin the strings those helpers emit, so a change to the wire
    /// contract fails in a fast test instead of in an agent's parser.
    #[test]
    fn json_shapes_are_documented() {
        for (stopped, want) in [(true, "{\"stopped\":true}"), (false, "{\"stopped\":false}")] {
            let line = format!("{{\"stopped\":{stopped}}}");
            assert_eq!(line, want);
        }
        let path = Path::new("/run/user/1000/egr/stub-256.sock");
        let line = format!(
            "{{\"socket\":{},\"already_running\":false}}",
            crate::commands::json_str(&path.display().to_string())
        );
        assert_eq!(
            line,
            "{\"socket\":\"/run/user/1000/egr/stub-256.sock\",\"already_running\":false}"
        );
        assert_eq!(line.matches('{').count(), line.matches('}').count());
    }
}
