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
//! One lock, taken by every test that mutates or depends on those variables.
//! Tests that only *read* the environment through the code under test
//! (`build_embedder`, `identity`, `select`) take it too, because "read" is a
//! dependency on the writer.
//!
//! It is a READ/WRITE lock, not a mutex, and the split is not decoration: the
//! four `locator_wiring_tests` that drive `quick::run` over the probe corpus
//! cost 18.7 s / 5.7 s / … each (they load the hs1 scorer in-process). Taking an
//! exclusive lock in all of them serialised ~30 s of work against every other
//! env-dependent test and doubled the suite: **50 s → 101 s** (measured twice,
//! `cargo test --release --bin egr`, 2026-11-24). Readers only need to exclude
//! WRITERS, so they share (`env_shared`) and the suite is back to its old
//! wall-clock. A test that calls `set_var` itself must take `env()`.
//!
//! Poisoning is treated as "the previous holder panicked": its env writes are
//! exactly as relevant either way, so the lock is recovered rather than
//! cascading one failure into every other test.

use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

fn lock() -> &'static RwLock<()> {
    static L: OnceLock<RwLock<()>> = OnceLock::new();
    L.get_or_init(|| RwLock::new(()))
}

/// Serialize as a WRITER on the process environment: for any test that calls
/// `set_var`/`remove_var` on an `EGR_*` variable. Hold the guard for the whole
/// test body that depends on it, not just the `set_var` call.
pub(crate) fn env() -> RwLockWriteGuard<'static, ()> {
    lock().write().unwrap_or_else(|poison| poison.into_inner())
}

/// Serialize as a READER: for a test that does not write the environment but
/// reaches code that reads it. Shares with other readers, excluded by writers —
/// which is the whole dependency. Hold it for the body: the guarantee is that
/// no writer runs while the test's env-dependent code is executing.
pub(crate) fn env_shared() -> RwLockReadGuard<'static, ()> {
    lock().read().unwrap_or_else(|poison| poison.into_inner())
}
