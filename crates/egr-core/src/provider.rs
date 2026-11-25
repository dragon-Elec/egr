//! The seam between `egr-core` and a heavy backend crate.
//!
//! Core owns the *policy* — which runtime a seat resolves to, which model a
//! name maps to, what a refusal says — and the backend crate owns the only
//! thing that needs burn or ort: the constructor and the forward. This module
//! is the single coupling: a backend installs one table of function pointers at
//! process start, and core calls through it.
//!
//! Why function pointers and not a trait object: the table is built from
//! `static` data in the backend crate, so there is nothing to allocate and no
//! lifetime to thread into `RuntimeKind::resolved_judge`, which runs before any
//! command and must not allocate.
//!
//! Why a `OnceLock` and not a global `Vec`: `egr` installs exactly one backend
//! per dependency family. A second install is a programming error, and it is
//! reported as one rather than silently replacing the first (constraint 6).

use anyhow::Result;
use std::sync::OnceLock;

use crate::embedder::{Embedder, LoadTimings};
use crate::infer::{InferenceRuntime, RuntimeKind};
use crate::models::registry::ModelSpec;

/// Builds a model's embedder for one runtime.
pub type OpenEmbedderFn = fn(&'static ModelSpec, RuntimeKind) -> Result<(Box<dyn Embedder>, LoadTimings)>;

/// What a heavy backend must provide.
pub struct Backend {
    /// The name in a message (`burn`). Named so a refusal says which build is
    /// missing rather than "unavailable".
    pub name: &'static str,
    /// The runtime implementation this build can execute.
    pub runtime: fn() -> Box<dyn InferenceRuntime>,
    /// Model constructors that need this backend's crates. The lookup key is
    /// the registry's `cli_name`, so adding a model stays a registry entry plus
    /// one row here.
    pub open: fn(cli_name: &str) -> Option<OpenEmbedderFn>,
    /// Non-panicking adapter probe. `Some(Err)` is a machine that has the
    /// backend compiled but no usable device; `None` means the backend cannot
    /// answer (today only burn can, and it owns the wgpu instance).
    pub probe: fn() -> Result<()>,
}

static BACKEND: OnceLock<Backend> = OnceLock::new();

/// Install the backend table. Errors when one is already installed: the
/// process would otherwise run with whichever crate happened to start first.
pub fn install(backend: Backend) -> Result<()> {
    BACKEND
        .set(backend)
        .map_err(|b| anyhow::anyhow!("a `{}` backend is already installed", b.name))
}

pub fn installed() -> Option<&'static Backend> {
    BACKEND.get()
}

/// The GPU probe's answer, or `None` when no GPU-capable backend is compiled.
/// A backend that IS installed and has no device answers `Some(Err(why))`.
pub fn probe() -> Option<Result<()>> {
    BACKEND.get().map(|b| (b.probe)())
}

/// The runtime a backend provides, if it provides this one.
pub fn runtime(kind: RuntimeKind) -> Option<Box<dyn InferenceRuntime>> {
    let b = BACKEND.get()?;
    let rt = (b.runtime)();
    (rt.kind() == kind).then_some(rt)
}

/// True when the installed backend can execute this runtime. The one predicate
/// every "is burn in this build" question now asks.
pub fn supports(kind: RuntimeKind) -> bool {
    runtime(kind).is_some()
}

/// A model constructor owned by the installed backend.
pub fn constructor(cli_name: &str) -> Option<OpenEmbedderFn> {
    (BACKEND.get()?.open)(cli_name)
}
