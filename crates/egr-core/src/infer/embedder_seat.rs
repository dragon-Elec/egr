//! The EMBEDDER seat's runtime default, and the probe that answers it.
//!
//! Split out of `infer/mod.rs` at the 35 KB cap. The JUDGE seat's default is
//! [`RuntimeKind::resolved_judge`]; this is its embedder twin, and the two are
//! different on purpose:
//!
//!   * the judge's artifact is one process's compute, so the GPU is a free
//!     default (4-5x warmer, `docs/REPORT-T4.md`);
//!   * the embedder's artifact is `vectors.bin`, which outlives the process and
//!     is recorded in the index (`meta.runtime`, see `commands/runtime.rs`).
//!     A default that differs between two invocations on the same index would
//!     put two incomparable vector populations in one file, so the index's
//!     recorded runtime wins on every OPEN and this function only decides a
//!     FRESH index.
//!
//! Measured on `probe/corpus` with a warm daemon, same shapes: burn/Vulkan
//! embeds at **32.74 chunks/s** against ort-int8's **11.97** (2.7x), and the
//! host RSS at batch is 413 MB against 1,097 MB. That is why burn is the
//! default when the machine can run it — but only when it can. A box with no
//! adapter stays on ort with one stderr line, never a failure: `index` must
//! keep working everywhere.
//!
//! ## Why a subprocess can answer here
//!
//! `provider::probe()` is installed by `egr-gpu`, which links the wgpu that
//! cubecl links. The front end `egr` links no burn, so in the process that runs
//! `index` the probe table is absent — but `index` must still decide. The
//! answer therefore comes from the binary that owns the probe:
//! `<egr-gpu> --probe-gpu`, which enumerates adapters and exits 0/1. It costs
//! one process start and the measured 12-19 ms probe (`gpu.rs`), paid once per
//! FRESH index; opening an existing index never probes because the recorded
//! runtime is the authority.

use anyhow::{Context, Result};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::infer::RuntimeKind;

/// A wedged driver must not hang an `index`; the probe itself measured 12-19 ms.
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// The runtime a NEW index is built with.
///
/// Order, and each step is observable:
/// 1. `EGR_INFER_RUNTIME` set (flag/env/file) WINS — an explicit pin is never
///    overridden.
/// 2. A usable Vulkan adapter (probe above) AND burn weights for the model this
///    run would pick. Both halves are load-bearing: probing without checking
///    weights would let `registry::pick(Burn)` fall through to the STUB on a box
///    that has the ONNX but not the safetensors, and write stub vectors into a
///    real index.
/// 3. Otherwise `ort`. A probe that answered "no adapter" is named on stderr
///    once per process (`--quiet` suppresses); no GPU-capable build at all is
///    silent because nothing was downgraded.
pub(super) fn resolve() -> Result<RuntimeKind> {
    if std::env::var("EGR_INFER_RUNTIME").is_ok() {
        return RuntimeKind::resolved();
    }
    match gpu_probe() {
        None => Ok(RuntimeKind::Ort),
        Some(Err(why)) => {
            note_once(&format!(
                "note: the embedder is on ort — no usable Vulkan adapter ({why}). \
                 Fix the driver for the GPU seat (2.7x faster indexing, ~680 MB less host \
                 RSS at batch), or pin `--infer-runtime burn` to be told instead of downgraded."
            ));
            Ok(RuntimeKind::Ort)
        }
        Some(Ok(())) => match burn_unusable_reason()? {
            None => Ok(RuntimeKind::Burn),
            Some(why) => {
                note_once(&format!("note: the embedder is on ort — {why}"));
                Ok(RuntimeKind::Ort)
            }
        },
    }
}

/// The adapter probe, answered by whoever can.
///
/// `None` means "this installation has no GPU-capable binary", which is the
/// silent case (an ort-only build did not downgrade anything). `Some(Err)` is a
/// machine fact the caller names on stderr.
fn gpu_probe() -> Option<Result<(), String>> {
    if let Some(answer) = crate::provider::probe() {
        return Some(answer.map_err(|e| format!("{e:#}")));
    }
    let bin = match crate::daemon::binary::path() {
        Ok(b) => b,
        Err(e) => {
            // A broken `EGR_GPU_BIN` is the user's own setting and must not be
            // swallowed; a plain missing sibling is an ort-only install.
            return std::env::var_os(crate::daemon::binary::ENV_BIN)
                .map(|_| Err(format!("{e:#}")));
        }
    };
    Some(external_probe(&bin))
}

/// Run `bin --probe-gpu` under a bound. The child's stderr is captured so a
/// refusal keeps its reason (the JSON hint names the adapter when this matters)
/// and a successful probe's `[gpu]` line does not leak into a quiet run.
fn external_probe(bin: &Path) -> Result<(), String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let mut child = Command::new(bin)
        .arg("--probe-gpu")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not run {} --probe-gpu: {e}", bin.display()))?;
    let deadline = Instant::now() + PROBE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => {
                let mut why = String::new();
                if let Some(mut err) = child.stderr.take() {
                    let _ = err.read_to_string(&mut why);
                }
                let why = why.trim();
                return Err(if why.is_empty() {
                    format!("{} --probe-gpu exited {status}", bin.display())
                } else {
                    why.to_string()
                });
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(25))
            }
            Ok(None) => {
                // A wedged driver: kill it and report, never hang the command.
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "{} --probe-gpu did not answer within {}s",
                    bin.display(),
                    PROBE_TIMEOUT.as_secs()
                ));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("wait for {} --probe-gpu: {e}", bin.display()));
            }
        }
    }
}

/// `None` when this run's embedder really exists on burn; `Some(why)` when it
/// does not and ort must take the seat.
///
/// A model with no burn weights is ordinary (only the ONNX is staged), not a
/// failure: `registry::pick(Burn)` would return the STUB there, and writing stub
/// vectors into a real index is the exact silent corruption this seat's
/// resolution must not cause.
fn burn_unusable_reason() -> Result<Option<String>> {
    let spec = crate::embedder::resolved_spec(RuntimeKind::Burn)
        .context("resolve the embedder for the burn seat")?;
    if !spec.runtimes.contains(&RuntimeKind::Burn) {
        return Ok(Some(format!(
            "`{}` has no burn arm at all (supported: {}), so there is nothing to gain",
            spec.name,
            spec.runtimes
                .iter()
                .map(|r| r.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    if !spec.ready(RuntimeKind::Burn) {
        return Ok(Some(format!(
            "`{}` has no burn weights staged at {} — the safe default is ort (the ONNX \
             artifact), not a rebuild that would fall through to the stub",
            spec.name,
            spec.dir().display()
        )));
    }
    Ok(None)
}

fn note_once(msg: &str) {
    static NOTED: std::sync::Once = std::sync::Once::new();
    let msg = msg.to_string();
    NOTED.call_once(|| crate::embedder::status_line(&msg));
}
