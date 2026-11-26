//! The burn/CubeCL dependency family: the GPU judge, gemma-on-burn, f2llm-on-
//! burn and the safetensors loader.
//!
//! Everything here used to live in `src/infer/` inside the one crate, so every
//! edit anywhere relinked the SPIR-V stack. Moved verbatim: the only edits are
//! path rewrites (`crate::safetensors` is `crate::safetensors` now) and
//! the `install()` entry point below.
//!
//! Core owns the policy (which runtime a seat resolves to); this crate owns the
//! only code that needs `burn`. [`install`] is the one link between them.

pub use egr_core::{
    artifacts, ceremony, chunker, commands, embedder, infer, limits, models,
};
pub use egr_proto as proto;

pub mod burn_bench;
pub mod burn_device;
/// f2llm-80M on burn/Vulkan: the measurement harness behind
/// `bench/f2llm-gpu/REPORT.md`. No shipped path calls it.
pub mod f2llm_bench;
pub mod burn_rt;
pub mod check_burn;
pub use check_burn::check_burn;
pub mod gemma2_rope;
pub mod gemma2_rt;
pub mod gemma2_seam;
pub mod gpu;
pub mod modernbert_scorer;
pub mod safetensors;

#[cfg(test)]
mod backend_tests;

use anyhow::Result;

use egr_core::embedder::{Embedder, LoadTimings};
use egr_core::infer::RuntimeKind;
use egr_core::models::registry::ModelSpec;

/// Register the burn backend with `egr-core`. Call once, at process start,
/// before any command can resolve a runtime.
pub fn install() -> Result<()> {
    egr_core::provider::install(egr_core::provider::Backend {
        name: "burn",
        runtime: || Box::new(burn_rt::BurnRuntime),
        open: |cli_name| match cli_name {
            // gemma is the one model whose two runtimes live in different
            // crates: its ort arm is in core, its burn arm here.
            "gemma" => Some(open_gemma_burn as OpenFn),
            _ => None,
        },
        probe: || gpu::probe().map_err(anyhow::Error::msg),
    })
}

type OpenFn = egr_core::provider::OpenEmbedderFn;

/// gemma on burn — the arm the registry cannot hold, because the constructor is
/// in this crate.
fn open_gemma_burn(
    spec: &'static ModelSpec,
    kind: RuntimeKind,
) -> Result<(Box<dyn Embedder>, LoadTimings)> {
    match kind {
        RuntimeKind::Burn => {
            let (e, t) = gemma2_seam::GemmaBurnEmbedder::open_timed(spec, kind)?;
            Ok((Box::new(e), t))
        }
        // Unreachable through `open_model` (the runtime is validated first);
        // named so a future ordering change cannot silently load the wrong arm.
        RuntimeKind::Ort => anyhow::bail!(
            "the burn backend cannot construct gemma on ort — the ort arm is built into egr-core"
        ),
    }
}
