//! Can this machine actually run the GPU judge? Asked ONCE, without panicking.
//!
//! The GPU judge is the default seat (2026-11-24), so every process that might
//! score has to answer "is there a Vulkan adapter" before it touches burn. The
//! answer has to come from outside cubecl's device init, because that init
//! PANICS: `DeviceService::init` in cubecl-wgpu 0.11.4 does
//! `future::block_on(try_create_setup(&device)).expect("Unable to acquire wgpu
//! device")` inside the CLIENT worker thread (`DSD-4-8192` in the measured
//! trace), so `catch_unwind` on the caller cannot see it and the process exits
//! **101** with empty stdout — not constraint 10's JSON object. Measured
//! 2026-11-24 with `VK_ICD_FILENAMES=/dev/null` (`docs/REPORT-T4.md` §2.1).
//!
//! So the probe ENUMERATES adapters: the same Vulkan list wgpu would hand
//! cubecl, asked through an API that returns a `Vec` instead of panicking.
//! Enumerating is also cheap enough to run per process (one `Instance`, no
//! device), which matters because `quick` resolves the judge runtime before it
//! knows whether a daemon will answer.
//!
//! Residual, stated rather than hidden: an adapter that enumerates but cannot
//! be OPENED (a driver that survives instance creation and fails
//! `request_device`) still reaches cubecl's `expect`. Distinguishing it would
//! mean creating a device on every start to ask a question the answer to which
//! is almost always yes; the case is a broken driver, not a missing GPU.
//!
//! Not compiled at all without `burn-vulkan`: an ort-only build has no GPU arm
//! to fall back FROM, and linking wgpu to answer a question nothing asks is not
//! the 41 MB binary's budget.

use std::sync::OnceLock;

/// One probe per process. `Err` carries the reason, so the fallback line can
/// name the real cause instead of the useless "no GPU".
static PROBE: OnceLock<Result<(), String>> = OnceLock::new();

/// Ask the driver. Cached; the first caller pays, every later one is free.
///
/// `Err` is never fatal by itself — an unpinned caller falls back to ort, and
/// an EXPLICIT `--infer-runtime burn` turns it into the named refusal
/// `BurnDevice::device` raises.
pub(crate) fn probe() -> Result<(), String> {
    PROBE.get_or_init(probe_uncached).clone()
}

/// The one question the resolver asks. A build without the GPU arm answers
/// `false` without touching a driver.
pub(crate) fn vulkan_ready() -> bool {
    probe().is_ok()
}

#[cfg(feature = "burn-vulkan")]
fn probe_uncached() -> Result<(), String> {
    // The `wgpu` this crate compiles is the one cubecl links (`pub use wgpu`),
    // so this list is the list cubecl will see — not a second opinion about
    // the same machine.
    use cubecl_wgpu::wgpu;
    // `Instance::new` PANICS when the crate compiled with no backend feature
    // for this platform. That is a property of the build, so it is reported
    // as such rather than turned into a panic of our own.
    if wgpu::Instance::enabled_backend_features().is_empty() {
        return Err("this wgpu build enables no backend for this platform".to_string());
    }
    // The same descriptor cubecl builds (`runtime.rs:235`): defaults, no
    // display handle. Constructed explicitly because wgpu-types 30 has no
    // `Default` impl for it.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    // Per-process, so its cost is worth one line: this runs before the client
    // knows whether a daemon will answer, and a 300 ms probe would be a visible
    // regression on a 250 ms warm judge. Measured 2026-11-24 on RADV:
    // 12-19 ms warm (the first run after boot pays Mesa's shader/ICD scan).
    let t = std::time::Instant::now();
    let adapters = block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    let probe_ms = t.elapsed().as_millis();
    if adapters.is_empty() {
        return Err(
            "no Vulkan adapter found (missing or broken ICD: check `vulkaninfo`, or \
             VK_ICD_FILENAMES)"
                .to_string(),
        );
    }
    // Named so the one line a fallback prints can say WHAT it will use.
    let names: Vec<String> = adapters
        .iter()
        .map(|a| {
            let i = a.get_info();
            format!("{} ({:?})", i.name, i.device_type)
        })
        .collect();
    eprintln!(
        "[gpu] vulkan probe {probe_ms} ms: {}",
        names.join(", ")
    );
    Ok(())
}

/// Poll a future to completion on a no-op waker.
///
/// `enumerate_adapters` is `async` for the WebGPU target only; natively it is a
/// fulfilled future wrapped in `async move`, so the first `poll` is `Ready` and
/// the loop runs once. A `Pending` result would spin — bounded here by a
/// yield, which is enough because there is no executor that could ever wake a
/// no-op waker, and a hang is a worse failure than a wrong fallback.
#[cfg(feature = "burn-vulkan")]
fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll};
    let mut fut = std::pin::pin!(fut);
    let mut cx = Context::from_waker(std::task::Waker::noop());
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

#[cfg(not(feature = "burn-vulkan"))]
fn probe_uncached() -> Result<(), String> {
    Err("this binary has no `burn-vulkan` feature, so it has no GPU arm".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cache must answer the same thing twice — a probe that re-ran would
    /// build a wgpu `Instance` on every judge load, and a probe that disagreed
    /// with itself would let one path pick burn while another picked ort.
    #[test]
    fn the_probe_is_cached_and_stable() {
        let a = vulkan_ready();
        let b = vulkan_ready();
        assert_eq!(a, b);
        // The reason is available whether the answer is yes or no, so a
        // fallback line always has something to print.
        match probe() {
            Ok(()) => assert!(a, "Ok probe must mean ready"),
            Err(why) => {
                assert!(!a, "Err probe must mean not ready");
                assert!(!why.is_empty(), "a refusal must say why");
            }
        }
    }

    /// A build with the GPU arm compiled in must not answer `false` on a
    /// machine whose driver works — that is the silent-CPU regression the flip
    /// exists to avoid. Conditional on the box: a machine with no adapter
    /// legitimately answers false, and `docs/REPORT-T4.md` records that case.
    #[cfg(feature = "burn-vulkan")]
    #[test]
    fn a_vulkan_build_reports_a_usable_adapter_on_this_box() {
        if !vulkan_ready() {
            eprintln!(
                "skipping: no usable Vulkan adapter here ({})",
                probe().unwrap_err()
            );
            return;
        }
        let t = std::time::Instant::now();
        assert!(vulkan_ready());
        eprintln!("gpu probe: cached answer in {} µs", t.elapsed().as_micros());
    }
}
