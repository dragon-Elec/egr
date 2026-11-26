//! Per-process GPU memory, read from `/proc/<pid>/fdinfo` — no driver
//! dependency, no new crate, works on whichever GPU stack happens to be live.
//!
//! Ported 2026-11-26 from an untracked `src/vram.rs` in the main checkout that
//! the workspace split never migrated; the integration tests in
//! `tests/daemon_cleanup.rs` shipped without it, so `status --fleet` carried no
//! `vram_mb` at all.
//!
//! **Two ways to double count, both measured on amdgpu (kernel 6.16).**
//!
//! - Two KEYS in one file: `drm-total-vram` and `drm-memory-vram` are the same
//!   accounting. pid 3085 summed both read 3.9 MB where it held 2.0 MB, so a
//!   file contributes its `drm-total-vram` when present, else the legacy key.
//! - Two FILES for one card: the figure is the process's total for that device,
//!   repeated in every fd's fdinfo. The hs1 daemon has two render-node fds, each
//!   reporting 873,700 KiB, while the whole card rose by 859 MB — summing files
//!   read **1,706 MB for 853 MB of memory**. So files are folded per
//!   `drm-pdev` (the device they belong to) with MAX, then summed across
//!   devices: one card's repeated accounting cannot inflate the number, and two
//!   different cards still both count.
//!
//! **0 is an answer, `Err` is "unknown"** (constraint 6): a process that has not
//! opened the GPU holds zero, which is a fact; a `/proc` we cannot read is not
//! zero and must never be printed as one.

use anyhow::{Context, Result};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Shared high-water mark. A `seen` flag rather than a `u64::MAX` sentinel:
/// the tracker folds samples with `fetch_max`, and no sentinel can ever be
/// lowered by `fetch_max` — 0 is a legitimate peak for a daemon that holds no
/// GPU memory, so "never sampled" has to be its own bit.
#[derive(Debug)]
pub(crate) struct Peak {
    mb: AtomicU64,
    seen: AtomicBool,
}

impl Peak {
    const fn new() -> Self {
        Self {
            mb: AtomicU64::new(0),
            seen: AtomicBool::new(false),
        }
    }

    /// Fold one sample in. `None` (an unreadable `/proc`) changes nothing:
    /// "could not read" must not become a number.
    fn record(&self, mb: Option<u64>) {
        let Some(mb) = mb else { return };
        self.mb.fetch_max(mb, Ordering::Relaxed);
        self.seen.store(true, Ordering::Relaxed);
    }

    /// `None` until the first successful sample, so an unreadable counter is
    /// reported as unavailable rather than as 0 MB.
    fn value(&self) -> Option<u64> {
        self.seen
            .load(Ordering::Relaxed)
            .then(|| self.mb.load(Ordering::Relaxed))
    }
}

impl Default for Peak {
    fn default() -> Self {
        Self::new()
    }
}

/// The daemon's high-water mark. One per process: a daemon *is* the process,
/// so a second tracker would only double the `/proc` reads.
static PEAK: Peak = Peak::new();

/// Sampling period for the peak tracker. The load transient this exists to
/// catch is >1 s (456 MB of f32 weights into VRAM, measured), and a read costs
/// a few `/proc` opens, so 250 ms resolves every spike that matters without
/// costing measurable CPU.
const PEAK_PERIOD: Duration = Duration::from_millis(250);

/// VRAM one process currently holds, in MiB. `Ok(0)` when it holds none;
/// `Err` when `/proc` cannot be read (missing pid, no permission).
pub(crate) fn current_mb(pid: u32) -> Result<u64> {
    let dir = format!("/proc/{pid}/fdinfo");
    let entries =
        std::fs::read_dir(&dir).with_context(|| format!("list {dir} to read GPU memory"))?;
    // (device, KiB of the largest single fd for that device)
    let mut per_device: Vec<(String, u64)> = Vec::new();
    for entry in entries {
        let entry = entry.with_context(|| format!("iterate {dir}"))?;
        // A fd closed between `read_dir` and this read is normal, not a
        // failure: the process is allowed to keep working while we look.
        let text = match std::fs::read_to_string(entry.path()) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(e).with_context(|| format!("read fdinfo {}", entry.path().display()))
            }
        };
        let Some((dev, kib)) = file_vram(&text) else {
            continue;
        };
        match per_device.iter_mut().find(|(d, _)| *d == dev) {
            Some((_, have)) => *have = (*have).max(kib),
            None => per_device.push((dev, kib)),
        }
    }
    Ok(per_device.iter().map(|(_, kib)| *kib).sum::<u64>() / 1024)
}

/// `(device, KiB)` an fdinfo file reports: `drm-total-vram` wins over
/// `drm-memory-vram` (same accounting, see the module docs), `None` when the fd
/// is not a drm client. The device is `drm-pdev` (`0000:03:00.0`), empty when
/// the driver omits it — an empty id groups all such fds together, which is the
/// safe direction (MAX, so it cannot inflate).
fn file_vram(text: &str) -> Option<(String, u64)> {
    let mut legacy = None;
    let mut dev = String::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        if key.trim() == "drm-pdev" {
            dev = value.to_string();
            continue;
        }
        let value = value.strip_suffix("KiB").unwrap_or(value).trim();
        let Ok(kib) = value.parse::<u64>() else {
            continue;
        };
        match key.trim() {
            "drm-total-vram" => return Some((dev, kib)),
            "drm-memory-vram" => legacy = Some(kib),
            _ => {}
        }
    }
    legacy.map(|kib| (dev, kib))
}

/// `(current, peak)` for THIS process, folding the current reading into the
/// peak first.
///
/// The stats reply samples here rather than waiting for the 250 ms thread: a
/// number is what `status` promises, and reading it on demand makes the first
/// `stats` after startup answer with a number instead of racing the sampler.
/// An unreadable `/proc` yields `(None, …)` — the wire carries `null`, which is
/// the telemetry for that case; a stderr line per `status --fleet` would be
/// noise, not information.
pub(crate) fn sample() -> (Option<u64>, Option<u64>) {
    let now = match current_mb(std::process::id()) {
        Ok(mb) => Some(mb),
        Err(_) => None,
    };
    PEAK.record(now);
    (now, PEAK.value())
}

/// Track this process's high-water VRAM on a 250 ms sampler until `stop`.
///
/// A thread rather than a hook at each forward: the peak happens while weights
/// are being copied to the card (one load, 1-3 s), and the worker cannot report
/// from inside that copy. The sampler is a few `/proc` opens per tick and never
/// touches the model, so it is not a second scheduler (SPEC §2.1).
pub(crate) fn start_sampler(stop: Arc<AtomicBool>) {
    let pid = std::process::id();
    let spawn = std::thread::Builder::new()
        .name("egr-vram".into())
        .spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                // One unreadable tick is not news and must not spam the log;
                // the high water simply stays where it was.
                PEAK.record(current_mb(pid).ok());
                // Sleep in slices so a stop request does not wait a whole
                // period; the thread is killed by process exit anyway.
                for _ in 0..5 {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(PEAK_PERIOD / 5);
                }
            }
        });
    if let Err(e) = spawn {
        // Diagnostics, not a dependency: a daemon that cannot sample VRAM still
        // serves vectors. Say so once rather than reporting a lie.
        eprintln!("serve: no VRAM peak sampler ({e}); peak will read unavailable");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The double-count this module exists to avoid: one file, both keys.
    ///
    /// The reference file's own tests called a `file_kib` that no longer
    /// existed, so they had never compiled — the port pins the function that
    /// actually ships.
    #[test]
    fn one_file_contributes_one_number_even_with_both_keys() {
        let text = "drm-total-vram:\t82208 KiB\ndrm-memory-vram:\t82208 KiB\n";
        assert_eq!(file_vram(text).map(|(_, k)| k), Some(82208));
        // The order must not matter: the total key still wins.
        let swapped = "drm-memory-vram:\t82208 KiB\ndrm-total-vram:\t82208 KiB\n";
        assert_eq!(file_vram(swapped).map(|(_, k)| k), Some(82208));
        // Only the legacy key: it is the number.
        assert_eq!(
            file_vram("drm-memory-vram:\t1024 KiB\n").map(|(_, k)| k),
            Some(1024)
        );
        // A plain GPU fd (amdgpu writes these for every client) is 0, not none.
        assert_eq!(
            file_vram("drm-memory-vram:\t0 KiB\n").map(|(_, k)| k),
            Some(0)
        );
        // A non-drm fd contributes nothing.
        assert_eq!(file_vram("pos:\t0\nflags:\t0100002\n"), None);
        assert_eq!(file_vram(""), None);
    }

    /// The device id rides along, because folding it is what stops two render
    /// fds of ONE card reading as two cards.
    #[test]
    fn the_device_is_the_pdev_when_the_driver_reports_it() {
        let text = "drm-pdev:\t0000:03:00.0\ndrm-total-vram:\t873700 KiB\n";
        assert_eq!(file_vram(text).unwrap().0, "0000:03:00.0");
        // No pdev: an empty id, which groups every such fd together (MAX, so
        // it can only under-report, never inflate).
        assert_eq!(file_vram("drm-total-vram:\t10 KiB\n").unwrap().0, "");
    }

    /// Two fds of one card report that card's total TWICE — 873,700 KiB each
    /// for 853 MB. Folding per device with MAX is the fix; a hand-sum here
    /// reproduces the 1,706 MB reading the module doc quotes.
    #[test]
    fn two_fds_of_one_card_do_not_double() {
        let a = "drm-pdev:\t0000:03:00.0\ndrm-total-vram:\t873700 KiB\n";
        let b = "drm-pdev:\t0000:03:00.0\ndrm-memory-vram:\t873700 KiB\n";
        let mut per: Vec<(String, u64)> = Vec::new();
        for text in [a, b] {
            let (dev, kib) = file_vram(text).unwrap();
            match per.iter_mut().find(|(d, _)| *d == dev) {
                Some((_, have)) => *have = (*have).max(kib),
                None => per.push((dev, kib)),
            }
        }
        assert_eq!(per.iter().map(|(_, k)| *k).sum::<u64>() / 1024, 853);
    }

    /// Our own process is readable and holds no GPU memory unless it opened one
    /// — the honest 0-vs-unknown split.
    #[test]
    fn own_process_is_readable_and_an_unknown_pid_is_an_error() {
        let mb = current_mb(std::process::id()).expect("our own fdinfo is readable");
        // This test binary does not open the GPU. Assert the value is a
        // plausible reading rather than a guess at the number: any GPU it does
        // hold is small, and an unreadable /proc would have been an Err.
        assert!(mb < 8192, "implausible VRAM for a test process: {mb} MB");
        assert!(
            current_mb(u32::MAX).is_err(),
            "an absent pid is unknown, not 0"
        );
    }

    /// Only a real sample makes the peak a number, and 0 counts as one.
    #[test]
    fn an_unsampled_peak_is_none_and_a_zero_sample_is_a_number() {
        let peak = Peak::default();
        assert_eq!(peak.value(), None, "no sample yet is unavailable, not 0");
        peak.record(None);
        assert_eq!(peak.value(), None, "an unreadable sample changes nothing");
        peak.record(Some(0));
        assert_eq!(
            peak.value(),
            Some(0),
            "0 MB is a real peak for a CPU-only daemon"
        );
        peak.record(Some(876));
        peak.record(Some(12));
        assert_eq!(peak.value(), Some(876), "peak must never go down");
    }
}
