//! `f2llm-bench stages`: what one page costs OFF the card, split by stage.
//!
//! Split out of `f2llm_bench.rs` at the 35 KB cap. A CHILD module on purpose:
//! it reads the parent harness's corpus/tokenizer/model helpers without making
//! them public, because the stage split must drive the same loader and the same
//! chunks the throughput sweep does (a second copy would prove nothing).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::infer::RuntimeKind;

use super::{corpus_chunks, corpus_root, open_arm, open_tokenizer, rss_hwm_mb, vram_mb};

/// This kernel does NOT expose `drm-engine-*` in fdinfo (checked 2026-11-27: a
/// live amdgpu client shows only the memory counters), so the driver's own
/// utilisation number is the direct answer to "is the card idle while the
/// process burns CPU?". 0 when the file is unreadable (no GPU / no driver).
fn gpu_busy_percent() -> u64 {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return 0;
    };
    let mut worst = 0u64;
    for entry in entries.flatten() {
        let path = entry.path().join("device/gpu_busy_percent");
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        if let Ok(pct) = text.trim().parse::<u64>() {
            worst = worst.max(pct);
        }
    }
    worst
}

/// 50 ms utilisation sampler: a page is 300 ms, so 100 ms would miss the busy
/// window it is meant to catch.
struct BusyPeak {
    stop: Arc<AtomicBool>,
    peak: Arc<AtomicU64>,
    sum: Arc<AtomicU64>,
    n: Arc<AtomicU64>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl BusyPeak {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(0));
        let sum = Arc::new(AtomicU64::new(0));
        let n = Arc::new(AtomicU64::new(0));
        let (s, p, m, c) = (stop.clone(), peak.clone(), sum.clone(), n.clone());
        let handle = std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                let pct = gpu_busy_percent();
                p.fetch_max(pct, Ordering::Relaxed);
                m.fetch_add(pct, Ordering::Relaxed);
                c.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        Self {
            stop,
            peak,
            sum,
            n,
            handle: Some(handle),
        }
    }

    fn stop(mut self) -> (u64, f64) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let n = self.n.load(Ordering::Relaxed).max(1);
        let mean = self.sum.load(Ordering::Relaxed) as f64 / n as f64;
        (self.peak.load(Ordering::Relaxed), mean)
    }
}

fn rss_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|l| {
                l.strip_prefix("VmRSS:")?
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .ok()
            })
        })
        .map(|kb| kb / 1024)
        .unwrap_or(0)
}

pub(super) fn run(json: bool) -> Result<()> {
    // SAFETY: the harness is single-threaded until it spawns no workers, and
    // the runtime reads this via `var_os` on the same thread.
    unsafe { std::env::set_var("EGR_BURN_STAGES", "1") };
    let rss_start = rss_mb();
    let (tok, tokenizer_load_ms) = open_tokenizer()?;
    let chunks = corpus_chunks(&corpus_root())?;
    anyhow::ensure!(
        chunks.len() >= 16,
        "probe corpus yielded {} chunks; the stage split needs 16",
        chunks.len()
    );
    let texts: Vec<String> = chunks.iter().take(16).map(|c| c.text.clone()).collect();

    let refs4: Vec<&str> = texts[..4].iter().map(String::as_str).collect();
    let t = Instant::now();
    let enc4 = tok
        .encode_batch(refs4, true)
        .map_err(|e| anyhow::anyhow!("tokenize 4: {e}"))?;
    let tokenize4_ms = t.elapsed().as_secs_f64() * 1000.0;
    let refs16: Vec<&str> = texts.iter().map(String::as_str).collect();
    let t = Instant::now();
    let enc16 = tok
        .encode_batch(refs16, true)
        .map_err(|e| anyhow::anyhow!("tokenize 16: {e}"))?;
    let tokenize16_ms = t.elapsed().as_secs_f64() * 1000.0;
    let rss_tokenizer = rss_mb();

    let (mut model, model_load_ms) = open_arm(RuntimeKind::Burn)?;
    let rss_loaded = rss_mb();
    let vram_loaded = vram_mb().unwrap_or(0);

    let t = Instant::now();
    model.embed(&enc4)?;
    let page4_ms = t.elapsed().as_secs_f64() * 1000.0;
    let rss_after_first = rss_mb();

    let t = Instant::now();
    let busy4 = BusyPeak::start();
    for _ in 0..9 {
        model.embed(&enc4)?;
    }
    let (busy4_peak, busy4_mean) = busy4.stop();
    let steady4_ms = t.elapsed().as_secs_f64() * 1000.0 / 9.0;
    let rss_after_ten = rss_mb();
    let vram_after_ten = vram_mb().unwrap_or(0);

    let t = Instant::now();
    let busy16 = BusyPeak::start();
    model.embed(&enc16)?;
    let (busy16_peak, busy16_mean) = busy16.stop();
    let page16_ms = t.elapsed().as_secs_f64() * 1000.0;
    let rss_end = rss_mb();
    let vram_end = vram_mb().unwrap_or(0);
    // The loader allocates one FULL f32 tensor at a time (`read_f32_streamed`:
    // `vec![0f32; rows*cols]`) and hands it to `Tensor::from_data`. HWM is how
    // the transient is proved: post-load RSS plus the largest tensor (~194 MB
    // for the 151936x320 embedding table).
    let rss_hwm = rss_hwm_mb();

    if json {
        println!(
            "{{\"tokenizer_load_ms\":{tokenizer_load_ms},\"tokenize4_ms\":{tokenize4_ms:.3},\"tokenize16_ms\":{tokenize16_ms:.3},\"model_load_ms\":{model_load_ms},\"rss_mb\":{{\"start\":{rss_start},\"tokenizer\":{rss_tokenizer},\"loaded\":{rss_loaded},\"after_first_page4\":{rss_after_first},\"after_10_pages4\":{rss_after_ten},\"end\":{rss_end},\"hwm\":{rss_hwm}}},\"vram_mb\":{{\"loaded\":{vram_loaded},\"after_10_pages4\":{vram_after_ten},\"end\":{vram_end}}},\"page4_ms\":{page4_ms:.3},\"steady_page4_ms\":{steady4_ms:.3},\"page16_ms\":{page16_ms:.3},\"gpu_busy_pct\":{{\"page4_peak\":{busy4_peak},\"page4_mean\":{busy4_mean:.1},\"page16_peak\":{busy16_peak},\"page16_mean\":{busy16_mean:.1}}}}}"
        );
    } else {
        println!("tokenizer load {tokenizer_load_ms} ms, tokenize 4 {tokenize4_ms:.3} ms, 16 {tokenize16_ms:.3} ms");
        println!("model load {model_load_ms} ms");
        println!("rss MB: start {rss_start}, tokenizer {rss_tokenizer}, loaded {rss_loaded}, first page4 {rss_after_first}, 10 pages4 {rss_after_ten}, end {rss_end}, hwm {rss_hwm}");
        println!("vram MB: loaded {vram_loaded}, 10 pages4 {vram_after_ten}, end {vram_end}");
        println!("page 4 rows {page4_ms:.3} ms (first), {steady4_ms:.3} ms steady; page 16 rows {page16_ms:.3} ms");
        println!("gpu busy % (sysfs gpu_busy_percent, 50 ms sampling): page4 peak {busy4_peak} mean {busy4_mean:.1}; page16 peak {busy16_peak} mean {busy16_mean:.1}");
    }
    Ok(())
}
