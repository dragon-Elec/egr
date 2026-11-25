//! Where a burn forward runs: `flex` (pure-Rust CPU) or `vulkan` (fused GPU).
//!
//! Split out of `burn_rt.rs` at the 35 KB cap, at the natural seam: this module
//! answers "which backend", `burn_rt` answers "which decoder". Nothing here knows
//! about pooling or tensor layouts.
//!
//! **`vulkan` is the default in a build that has it** (2026-11-24, the day the
//! GPU judge became the shipped judge): the judge is 4-5x faster warm and the
//! daemon holds ~290 MB less system RSS there, so a flex default was a banner
//! on a feature nobody would find. `flex` remains the arm for a machine with no
//! Vulkan adapter and the explicit CPU/null-test arm. What is NOT allowed is
//! either one silently standing in for the other: the device is chosen by the
//! non-panicking probe in [`crate::infer::gpu`], announced on stderr, and an
//! explicit `EGR_BURN_DEVICE=vulkan` on a box with no adapter is a named error
//! (constraint 6) rather than a CPU run labelled GPU.
//!
//! A value that is ever swept starts as a knob (repo rule), so this reads
//! `EGR_BURN_DEVICE`. Env-only for now; a `--burn-device` flag can come later
//! without changing this parser (the flag tier would call [`BurnDevice::parse`]
//! and set the env `Config::apply` already resolves).

use anyhow::Result;
use burn::tensor::Device;

/// A requested Vulkan device on a machine with no usable adapter.
///
/// An environment fact (missing/broken ICD; repro `VK_ICD_FILENAMES=/dev/null`),
/// so no retry fixes it. A distinct type because the DAEMON must reach the same
/// verdict several frames away: `residents` turns it into a permanent refusal,
/// else the client is told "scores in-process" for a run that fails there too.
#[derive(Debug)]
pub(crate) struct NoAdapter(pub(crate) String);

impl std::fmt::Display for NoAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "burn was asked for on Vulkan but this machine has no usable Vulkan adapter: {}. \
             Run with `--infer-runtime ort` (the judge uses it on its own when no adapter is \
             found), or set EGR_BURN_DEVICE=flex to run burn on the CPU.",
            self.0
        )
    }
}

impl std::error::Error for NoAdapter {}

impl NoAdapter {
    /// The remedy for the JSON `hint`, carried on the error so the CLI does not
    /// mine the message for it.
    pub(crate) fn hint(&self) -> &'static str {
        "pass --infer-runtime ort (the judge's own default when no adapter is found), \
         or set EGR_BURN_DEVICE=flex to run burn on the CPU"
    }
}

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
    ///
    /// UNSET resolves to the GPU when this build has it and the machine can
    /// open one — the shipped default since 2026-11-24. The fallback to flex on
    /// a box with no adapter is NAMED here, because the alternative (a flex
    /// run that looks like a `--infer-runtime burn` request satisfied) is the
    /// exact mislabel `announce` exists to prevent.
    pub(crate) fn from_env() -> Result<Self> {
        match std::env::var("EGR_BURN_DEVICE") {
            Err(_) => Self::default_device(),
            Ok(v) => BurnDevice::parse(&v).ok_or_else(|| {
                anyhow::anyhow!(
                    "EGR_BURN_DEVICE={v:?} is not a burn device — use `flex` (pure-Rust CPU) or \
                     `vulkan` (fused GPU, needs --features burn-vulkan)"
                )
            }),
        }
    }

    /// The unset-env default: GPU when this build has the arm and an adapter
    /// exists, else CPU.
    ///
    /// Split decided 2026-11-24 (REPORT-T4 §3.1): an EXPLICIT burn pin gets a
    /// hard [`NoAdapter`] error — a flex run labelled GPU is the mislabel
    /// `announce` prevents. An unpinned caller falls back to flex and says so
    /// on stderr (`--quiet` suppresses).
    fn default_device() -> Result<Self> {
        if !cfg!(feature = "burn-vulkan") {
            return Ok(BurnDevice::Flex);
        }
        match crate::infer::gpu::probe() {
            Ok(()) => Ok(BurnDevice::Vulkan),
            Err(why) => {
                if burn_runtime_is_pinned() {
                    // Explicit: an environment fact the caller can act on.
                    return Err(anyhow::Error::new(NoAdapter(why)));
                }
                crate::embedder::status_line(&format!(
                    "[burn] no Vulkan adapter ({why}) — using the flex CPU backend. The judge \
                     is 4-5x slower here; fix the driver for the GPU arm, or pin \
                     `--infer-runtime ort` to skip burn entirely."
                ));
                Ok(BurnDevice::Flex)
            }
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
    /// The trap this closes is the DEFAULT, not a bad value: a flex run with no
    /// line saying so reads as a GPU number, and the default USED to be flex.
    /// Measured 2026-11-17: the fused gemma bench on flex ran 201 tok/s at
    /// 32x160, so the mislabel is not hypothetical. Since the default flipped to
    /// Vulkan the line earns its keep the other way round — a flex line now
    /// means "explicitly asked for, or no adapter found". stderr, never stdout
    /// (stdout is the JSON contract, §2.10).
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
                "flex CPU (explicit, or no Vulkan adapter — see the line above; a vulkan feature IS compiled in)"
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
    ///
    /// Call this BEFORE [`announce`](Self::announce): a refused run printed
    /// `vulkan (fused + autotuned GPU)` first (measured 2026-11-24), and that
    /// line was the only thing a human saw above the error.
    pub(crate) fn device(self) -> Result<Device> {
        match self {
            BurnDevice::Flex => Ok(Device::flex()),
            BurnDevice::Vulkan => {
                #[cfg(feature = "burn-vulkan")]
                {
                    // Probe BEFORE the device exists: cubecl's init does
                    // `.expect("Unable to acquire wgpu device")` on its own
                    // thread, so a missing adapter is an uncatchable panic and
                    // exit 101 with empty stdout (T4 §2.1).
                    if let Err(why) = crate::infer::gpu::probe() {
                        return Err(anyhow::Error::new(NoAdapter(why)));
                    }
                    // cubecl's device init PANICS on a missing adapter, on its
                    // own worker thread (T4 §2.1 / `gpu.rs`), so the refusal
                    // has to happen here, before any tensor exists. Reachable
                    // only through an explicit `EGR_BURN_DEVICE=vulkan` — the
                    // unset default already picked flex with a note.
                    if let Err(why) = crate::infer::gpu::probe() {
                        anyhow::bail!(
                            "EGR_BURN_DEVICE=vulkan was requested but this machine has no \
                             usable Vulkan adapter: {why}. Run with `--infer-runtime ort` \
                             (the default judge falls back there on its own), or set \
                             EGR_BURN_DEVICE=flex to use burn on the CPU."
                        );
                    }
                    // The tune cache MUST be given a home before the first
                    // device is created, or cubecl's autotuner pays for every
                    // shape on every process start: measured 2026-11-24, a
                    // fresh daemon's first query cost 3.84-3.88 s against 265-276 ms
                    // steady, on top of a one-off 20.7 s the first time Mesa's
                    // shader cache was cold too. The `persistence` feature alone
                    // is not enough — `environment::set_root` is what decides
                    // WHERE, and with no root the store is memory-only.
                    init_tune_cache();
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

#[cfg(feature = "burn-vulkan")]
mod tune_cache {
    use std::sync::Once;

    static ONCE: Once = Once::new();

    /// Point cubecl's persistent stores at a stable directory and activate a
    /// named environment, once per process.
    ///
    /// `environment::activate` also drops the compiled artifacts memoized for
    /// the previous environment, and the docs warn that switching repeatedly at
    /// startup costs one recompilation per kernel — so this runs exactly once,
    /// before the first device exists, and never again.
    ///
    /// The directory is `$XDG_CACHE_HOME/egr/cubecl` (falling back to
    /// `$HOME/.cache`, then to the temp dir). A location we cannot write is
    /// reported on stderr rather than silently degrading to memory-only: the
    /// visible symptom of that degradation is a 3.9 s stall per daemon start,
    /// which is exactly the kind of "it is just slow" nobody investigates.
    pub(super) fn init() {
        ONCE.call_once(|| {
            let root = match dirs_cache() {
                Some(d) => d,
                None => {
                    eprintln!(
                        "[burn] no writable cache dir for the tune cache — this daemon will \
                         re-tune every shape on every start (~3.9 s on the first query)"
                    );
                    return;
                }
            };
            if let Err(e) = std::fs::create_dir_all(&root) {
                eprintln!(
                    "[burn] could not create the tune-cache dir {}: {e} — this daemon will \
                     re-tune every shape on every start (~3.9 s on the first query)",
                    root.display()
                );
                return;
            }
            // ORDER IS THE WHOLE FIX. `set_root`/`activate` alone are not
            // enough: the FIRST call to `CubeClRuntimeConfig::get()` — which
            // happens when the device is created — runs `on_loaded()`, and
            // `on_loaded` re-applies `activate(name)` + `set_root(path)` from
            // ITS OWN config, whose defaults are "default" and
            // `CacheConfig::Target` (i.e. `<workspace>/target/environment`).
            // Measured 2026-11-24: the cache landed in
            // `target/environment/default.db` and `~/.cache/egr/cubecl` stayed
            // empty, so every daemon start re-tuned from scratch.
            //
            // Seeding the config first means `on_loaded` applies OUR values,
            // and it is the only way to also turn on `compilation.cache`,
            // which defaults to FALSE (`cubecl-server`'s `compilation_store`
            // returns `None` when it is off, so compiled SPIR-V is never
            // persisted). Measured: 57 kernels recompiled on every cold call,
            // 2.86-2.91 s against 0.25-0.27 s warm.
            // `try_set` is a `RuntimeConfig` trait method, not an inherent one.
            use cubecl::config::RuntimeConfig as _;
            let mut cfg = cubecl::config::CubeClRuntimeConfig::default();
            cfg.environment.name = "egr-vulkan".to_string();
            cfg.environment.path = cubecl::config::cache::CacheConfig::Directory(root.clone());
            cfg.compilation.cache = true;
            // `try_set` keeps a config the application already set (and a
            // `cubecl.toml` found on disk wins over this default, which is the
            // documented precedence). It runs `on_loaded` under its own lock,
            // so the environment is switched before any device exists.
            if !cubecl::config::CubeClRuntimeConfig::try_set(cfg) {
                eprintln!(
                    "[burn] a cubecl configuration was already set; keeping it (tune cache \
                     may not be at {})",
                    root.display()
                );
            }
            eprintln!("[burn] tune cache: {}", root.display());
        });
    }

    fn dirs_cache() -> Option<std::path::PathBuf> {
        let base = std::env::var_os("XDG_CACHE_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache"))
            })
            .unwrap_or_else(std::env::temp_dir);
        Some(base.join("egr").join("cubecl"))
    }
}

#[cfg(feature = "burn-vulkan")]
use tune_cache::init as init_tune_cache;

/// Did this process NAME burn (`--infer-runtime burn` / `EGR_INFER_RUNTIME=burn`)?
///
/// Decides hard-error vs named fallback when no adapter exists.
/// `EGR_BURN_DEVICE=vulkan` does not ask: `device()` refuses for it.
fn burn_runtime_is_pinned() -> bool {
    matches!(
        std::env::var("EGR_INFER_RUNTIME").ok().as_deref(),
        Some(v) if v.trim().eq_ignore_ascii_case("burn")
    )
}
