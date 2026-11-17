//! Where a burn forward runs: `flex` (pure-Rust CPU) or `vulkan` (fused GPU).
//!
//! Split out of `burn_rt.rs` at the 35 KB cap, at the natural seam: this module
//! answers "which backend", `burn_rt` answers "which decoder". Nothing here knows
//! about pooling or tensor layouts.
//!
//! `flex` is the default and the only backend a `burn-rt` build links; `vulkan`
//! needs `--features burn-vulkan` AND a GPU. A value that is ever swept starts as
//! a knob (repo rule), so this reads `EGR_BURN_DEVICE`. Env-only for now; a
//! `--burn-device` flag can come later without changing this parser (the flag
//! tier would call [`BurnDevice::parse`] and set the env `Config::apply` already
//! resolves).

use anyhow::Result;
use burn::tensor::Device;

/// Where a burn forward runs.
///
/// `flex` is the default and the only device linked into a `burn-rt` build;
/// `vulkan` needs `--features burn-vulkan` AND a GPU. A value that is ever swept
/// starts as a knob (repo rule), so this reads `EGR_BURN_DEVICE`. Env-only for
/// now; a `--burn-device` flag can be added later without changing this parser
/// (the flag tier would call [`Device::parse`] and set the env `Config::apply`
/// already resolves).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BurnDevice {
    Flex,
    Vulkan,
}

impl BurnDevice {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "flex" | "cpu" => Some(BurnDevice::Flex),
            "vulkan" | "gpu" => Some(BurnDevice::Vulkan),
            _ => None,
        }
    }

    /// Resolve the device for this process. A junk value is a loud error, never
    /// a silent fallback: `EGR_BURN_DEVICE=vulcan` quietly running on flex is
    /// how somebody benches the CPU for an afternoon and calls it a GPU number.
    pub(crate) fn from_env() -> Result<Self> {
        match std::env::var("EGR_BURN_DEVICE") {
            Err(_) => Ok(BurnDevice::Flex),
            Ok(v) => BurnDevice::parse(&v).ok_or_else(|| {
                anyhow::anyhow!(
                    "EGR_BURN_DEVICE={v:?} is not a burn device — use `flex` (pure-Rust CPU) or \
                     `vulkan` (fused GPU, needs --features burn-vulkan)"
                )
            }),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            BurnDevice::Flex => "flex",
            BurnDevice::Vulkan => "vulkan",
        }
    }

    /// The backend this build will ACTUALLY run, as one stderr line, printed on
    /// every burn session load (ADR-001 §6: no silent failures).
    ///
    /// The trap this closes is the DEFAULT, not a bad value: `EGR_BURN_DEVICE`
    /// unset resolves to flex, and without a line saying so a user reads a
    /// 200 tok/s flex number as a GPU number. Measured 2026-11-17: the fused
    /// gemma bench on flex ran 201 tok/s at 32x160, so the mislabel is not
    /// hypothetical. stderr, never stdout (stdout is the JSON contract, §2.10).
    pub(crate) fn announce(self) {
        // The fused flag composes with autotune independently
        // (burn-vulkan-fused vs burn-vulkan-autotuned vs burn-vulkan-full), so
        // the device alone does not identify the feature state of the binary —
        // name BOTH. The 2026-11-17 defect this closes: the unfused arm printed
        // "(fused GPU)" because the string was gated on plain burn-vulkan,
        // which every GPU build enables.
        let gpu = match (
            self,
            cfg!(feature = "burn-vulkan"),
            cfg!(feature = "burn-vulkan-fused"),
            cfg!(feature = "burn-vulkan-autotuned"),
        ) {
            (BurnDevice::Vulkan, true, false, false) => "vulkan (GPU, fusion off)".to_string(),
            (BurnDevice::Vulkan, true, true, false) => "vulkan (fused GPU, autotune off)".to_string(),
            (BurnDevice::Vulkan, true, false, true) => "vulkan (autotuned GPU, fusion off)".to_string(),
            (BurnDevice::Vulkan, true, true, true) => "vulkan (fused + autotuned GPU)".to_string(),
            (BurnDevice::Vulkan, false, _, _) => "flex CPU — EGR_BURN_DEVICE=vulkan                                                     was requested but this binary has no burn-vulkan                                                     feature; the load will fail rather than fall back"
                .to_string(),
            (BurnDevice::Flex, true, _, _) => {
                "flex CPU (explicit; a vulkan feature IS compiled in —                                                  set EGR_BURN_DEVICE=vulkan for the GPU arm)"
                    .to_string()
            }
            (BurnDevice::Flex, false, _, _) => "flex CPU (vulkan feature not compiled in)".to_string(),
        };
        eprintln!("[burn] backend: {gpu}");
    }

    /// The burn handle. `Default::default()` inside `Device::vulkan` is the
    /// backend config, not a device pick — the returned handle is what every
    /// tensor is pinned to (the bekko probe's heterogeneous-device bug was
    /// mixing an `Auto` handle with a Vulkan one).
    pub(crate) fn device(self) -> Result<Device> {
        match self {
            BurnDevice::Flex => Ok(Device::flex()),
            BurnDevice::Vulkan => {
                #[cfg(feature = "burn-vulkan")]
                {
                    Ok(Device::vulkan(Default::default()))
                }
                #[cfg(not(feature = "burn-vulkan"))]
                {
                    // Not linked in at all on a flex build, so a request for it
                    // must fail loudly rather than fall back to CPU and produce
                    // a "GPU" number that is really a flex number.
                    anyhow::bail!(
                        "EGR_BURN_DEVICE=vulkan needs a binary built with the `burn-vulkan` \
                         feature, and this one was not (it links only the flex CPU backend). \
                         Rebuild with `cargo build --release --features burn-vulkan`, or set \
                         EGR_BURN_DEVICE=flex."
                    )
                }
            }
        }
    }
}
