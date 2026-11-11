//! Test-only serialization for process-global state.
//!
//! `cargo test` runs every test in one process, in parallel threads. The daemon
//! tests must set `EGR_NO_DAEMON` / `EGR_EMBEDDER` / `EGR_SOCKET`, which are
//! process-global — one test's environment is every concurrent test's
//! environment. Without a lock, `no_daemon_forces_the_in_process_path` flips the
//! flag under a neighbour that expects a live daemon, and the neighbour fails
//! intermittently. That is a *test* bug, but a flaky test is worse than none:
//! it teaches people to rerun instead of read.
//!
//! One mutex, taken by every test that mutates or depends on those variables.
//! Tests that only *read* the environment through the code under test
//! (`build_embedder`, `identity`, `select`) take it too, because "read" is a
//! dependency on the writer.
//!
//! Poisoning is treated as "the previous holder panicked": its env writes are
//! exactly as relevant either way, so the lock is recovered rather than
//! cascading one failure into every other test.

use std::sync::{Mutex, MutexGuard, OnceLock};

fn lock() -> &'static Mutex<()> {
    static L: OnceLock<Mutex<()>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(()))
}

/// Serialize on the process environment. Hold the guard for the whole test body
/// that depends on it, not just the `set_var` call.
pub(crate) fn env() -> MutexGuard<'static, ()> {
    lock().lock().unwrap_or_else(|poison| poison.into_inner())
}
