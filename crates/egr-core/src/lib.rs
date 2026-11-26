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

/// Repo root at compile time, for the artifact and fixture paths that used to
/// ride on `CARGO_MANIFEST_DIR` (models/, probe/corpus, bench/). Set by
/// `build.rs`; the workspace split moved the manifest two levels down.
pub const REPO_ROOT: &str = env!("EGR_REPO_ROOT");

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
