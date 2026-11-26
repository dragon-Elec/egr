//! Integration tests for `egr serve`: the real binary, a real unix socket, a
//! real model load — against the tiny `stub` backend so it costs milliseconds
//! instead of ~500 ms.
//!
//! Why integration rather than unit: every property here is about *process*
//! behaviour — exit codes, stdout shape, the single-instance mutex, socket
//! cleanup. A unit test that called the functions directly would prove the
//! functions are consistent with each other, not that the tool behaves as
//! SPEC §7.0 says an agent observes it.
//!
//! Isolation: every test gets its own temp directory and its own socket through
//! `support::Sandbox`, and `EGR_EMBEDDER=stub` names a distinct `model_id` so
//! these can never collide with a real f2llm daemon a developer has running.
//!
//! This is ONE cargo test target built from four subject modules — daemon
//! lifecycle, the socket/stale-node gate, index-vs-daemon parity, and ceremony
//! identity — rather than one 44 KB file. Cargo runs each top-level `tests/*.rs`
//! as a separate binary, but `tests/serve/main.rs` with `mod` children stays one
//! binary, which is why the split costs no extra link.

#[path = "../support/mod.rs"]
mod support;

mod identity;
mod lifecycle;
mod parity;
mod socket;
