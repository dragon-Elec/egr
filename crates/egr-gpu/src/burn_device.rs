//! Where a burn forward runs: `vulkan` (fused GPU), and nothing else.
//!
//! Split out of `burn_rt.rs` at the 35 KB cap, at the natural seam: this module
//! answers "which backend", `burn_rt` answers "which decoder". Nothing here knows
//! about pooling or tensor layouts.
//!
//! **The shipped runtime set is exactly two: `ort` (CPU) and `burn` (Vulkan).**
//! burn's `flex` backend is its portable/wasm-oriented CPU arm; it was the old
//! null arm for benches, and it is gone as a selectable device — ORT owns the
//! CPU seat, so `--infer-runtime ort` is the one CPU story and a burn request
//! never quietly becomes a second, slower one. What is NOT allowed is a silent
//! device choice: the device is announced on stderr, and an explicit
//! `EGR_BURN_DEVICE=vulkan` (or an explicit burn pin) on a box with no adapter
//! is a named [`NoAdapter`] error (constraint 6), never a CPU run labelled GPU.
//!
//! A value that is ever swept starts as a knob (repo rule), so this reads
//! `EGR_BURN_DEVICE`. Env-only for now; a `--burn-device` flag can come later
//! without changing this parser (the flag tier would call [`BurnDevice::parse`]
//! and set the env `Config::apply` already resolves).

use anyhow::Result;
use burn::tensor::Device;

// One definition, in core: the CLI and the daemon classify this error type
// several frames from where it is raised, so both sides must name the same one.
pub use egr_core::infer::NoAdapter;

/// Where a burn forward runs. One variant on purpose: exhaustion, not a
/// placeholder — adding a device back means a measurement that justifies it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BurnDevice {
    Vulkan,
}

impl BurnDevice {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "vulkan" | "gpu" => Some(BurnDevice::Vulkan),
            _ => None,
        }
    }

    /// Resolve the device for this process. A junk value is a loud error, never
    /// a silent fallback: `EGR_BURN_DEVICE=vulcan` quietly running somewhere
    /// else is how somebody benches the wrong engine for an afternoon.
    pub(crate) fn from_env() -> Result<Self> {
        match std::env::var("EGR_BURN_DEVICE") {
            Err(_) => Self::default_device(),
            Ok(v) => BurnDevice::parse(&v).ok_or_else(|| {
                anyhow::anyhow!(
                    "EGR_BURN_DEVICE={v:?} is not a burn device — the only arm is `vulkan` \
                     (fused GPU; needs a usable Vulkan adapter). ORT owns the CPU seat: use \
                     `--infer-runtime ort` for a CPU run."
                )
            }),
        }
    }

    /// The unset-env default: Vulkan when the machine can open an adapter,
    /// otherwise a hard [`NoAdapter`].
    ///
    /// There is deliberately no CPU fallback. An unpinned caller resolves its
    /// runtime BEFORE reaching here (`RuntimeKind::resolved_judge` /
    /// `resolved_embedder` both probe), so a burn load arriving without an
    /// adapter is either an explicit pin — which must be told, not downgraded —
    /// or a machine whose driver broke between the probe and the load, which
    /// must also be told. A flex run labelled `--infer-runtime burn` is exactly
    /// the mislabel `announce` exists to prevent.
    fn default_device() -> Result<Self> {
        match crate::gpu::probe() {
            Ok(()) => Ok(BurnDevice::Vulkan),
            Err(why) => Err(anyhow::Error::new(NoAdapter(why))),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            BurnDevice::Vulkan => "vulkan",
        }
    }

    /// The backend this build will ACTUALLY run, as one stderr line, printed on
    /// every burn session load (ADR-001 §6: no silent failures). stderr, never
    /// stdout (stdout is the JSON contract, §2.10).
    ///
    /// Fusion and autotune are unconditional `burn-wgpu` features in this
    /// binary (`crates/egr-gpu/Cargo.toml`), so the label is a statement about
    /// the build, not a runtime flag. It used to depend on those features
    /// because the unfused arm printed "(fused GPU)".
    pub(crate) fn announce(self) {
        match self {
            BurnDevice::Vulkan => eprintln!("[burn] backend: vulkan (fused + autotuned GPU)"),
        }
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
            BurnDevice::Vulkan => {
                // Probe BEFORE the device exists: cubecl's init does
                // `.expect("Unable to acquire wgpu device")` on its own
                // thread, so a missing adapter is an uncatchable panic and
                // exit 101 with empty stdout (T4 §2.1).
                if let Err(why) = crate::gpu::probe() {
                    return Err(anyhow::Error::new(NoAdapter(why)));
                }
                // The tune cache MUST be given a home before the first device
                // is created, or cubecl's autotuner pays for every shape on
                // every process start: measured 2026-11-24, a fresh daemon's
                // first query cost 3.84-3.88 s against 265-276 ms steady, on
                // top of a one-off 20.7 s the first time Mesa's shader cache
                // was cold too. The `persistence` feature alone is not enough —
                // `environment::set_root` is what decides WHERE, and with no
                // root the store is memory-only.
                init_tune_cache();
                Ok(Device::vulkan(Default::default()))
            }
        }
    }
}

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

use tune_cache::init as init_tune_cache;
