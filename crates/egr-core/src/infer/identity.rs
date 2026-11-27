//! `(model_id, dim)` without loading a model — split out of `infer/mod.rs` at
//! the 35 KB cap.
//!
//! One reader for the client, the daemon and the dry run, so the three cannot
//! disagree about which model an index/socket refers to (SPEC §7.0). The
//! runtime is a parameter because the embedder seat's answer is not always
//! `EGR_INFER_RUNTIME`: an existing index's recorded runtime is the authority
//! (`crate::commands::runtime`), and `registry::pick` requires THAT runtime's
//! weights — passing the wrong one would name a socket for a model the run
//! cannot load.

use anyhow::Result;

use super::RuntimeKind;

/// [`identity_with`] on the process's own runtime. Test-only: every
/// runtime-aware caller passes the runtime it resolved.
#[cfg(test)]
pub(crate) fn identity() -> Result<(String, u32)> {
    identity_with(RuntimeKind::resolved()?)
}

/// `(model_id, dim)` for the model `runtime` would load, resolved WITHOUT
/// loading anything.
///
/// Resolution order is the registry's: an explicit `EGR_EMBEDDER` wins,
/// otherwise auto-detection. The stub's identity never fails and needs no
/// artifacts, so a box with nothing staged still gets an answer.
pub(crate) fn identity_with(runtime: RuntimeKind) -> Result<(String, u32)> {
    use crate::models::registry;
    if let Some(name) = std::env::var("EGR_EMBEDDER").ok() {
        // Embedder-scoped on purpose: a JUDGE entry has an identity too (it
        // hashes real artifacts), and letting that name pick a socket would
        // put a cross-encoder's id where an index's `model_id` belongs.
        let spec = registry::embedder_by_cli_name(&name).ok_or_else(|| {
            anyhow::anyhow!(
                "EGR_EMBEDDER must be one of: {} (got '{name}')",
                registry::embedder_cli_names()
            )
        })?;
        return (spec.identity)(spec);
    }
    let spec = registry::pick(runtime);
    (spec.identity)(spec)
}
