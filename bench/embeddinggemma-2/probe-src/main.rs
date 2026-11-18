//! Probe driver for the hand-written EmbeddingGemma-2 burn port.
//!
//! Modes are separate process runs on purpose: the numerics gate, the flex CPU
//! memory sweep and the Vulkan sweep each get a fresh process, so an RSS or VRAM
//! reading can never be polluted by an earlier mode's allocator state (house
//! rule: one model session per process).

use std::io::Write;
use std::time::Instant;

use burn::tensor::{Device, Int, Tensor, TensorData};
use tokenizers::Tokenizer;

mod loader;
mod model;

use model::Model;

/// VmRSS and VmHWM straight from /proc, in MB. VmHWM is the thing that matters
/// for a resident-footprint claim: RSS can be handed back, the high-water mark
/// cannot.
fn mem() -> (f64, f64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut rss = 0.0;
    let mut hwm = 0.0;
    for line in s.lines() {
        let pick = |prefix: &str| -> Option<f64> {
            line.strip_prefix(prefix).and_then(|rest| {
                rest.trim()
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                    .map(|kb| kb / 1024.0)
            })
        };
        if let Some(v) = pick("VmRSS:") {
            rss = v;
        }
        if let Some(v) = pick("VmHWM:") {
            hwm = v;
        }
    }
    (rss, hwm)
}

/// VRAM in use, in bytes, or `None` when the node does not exist.
///
/// The card index is NOT hardcoded to card0: on this box the RX 580 enumerates
/// as `card1` (card0 is the i915-less primary with no amdgpu DRM node), so a
/// card0-only path silently returns None and a VRAM claim would quietly read as
/// "no GPU" instead of a number. Probing a small range keeps that honest.
fn vram_used() -> Option<u64> {
    (0..4).find_map(|c| {
        std::fs::read_to_string(format!("/sys/class/drm/card{c}/device/mem_info_vram_used"))
            .ok()
            .and_then(|s| s.trim().parse().ok())
    })
}

fn vram_total() -> Option<u64> {
    (0..4).find_map(|c| {
        std::fs::read_to_string(format!("/sys/class/drm/card{c}/device/mem_info_vram_total"))
            .ok()
            .and_then(|s| s.trim().parse().ok())
    })
}

/// Board power in watts, read from the amdgpu hwmon node.
///
/// `power1_input` is in MICROwatts. This box caps the card at 80 W
/// (`power1_cap`), so a "watts" column without saying which rail it is would be
/// misleading; the caller prints the cap next to it.
fn gpu_power_w() -> Option<f64> {
    (0..4).find_map(|c| {
        let base = format!("/sys/class/drm/card{c}/device/hwmon");
        let entries = std::fs::read_dir(&base).ok()?;
        for e in entries.flatten() {
            let p = e.path().join("power1_input");
            if let Ok(s) = std::fs::read_to_string(&p) {
                if let Ok(uw) = s.trim().parse::<f64>() {
                    return Some(uw / 1e6);
                }
            }
        }
        None
    })
}

fn gpu_vram_str() -> String {
    match (vram_used(), vram_total()) {
        (Some(u), Some(t)) => format!("{:.0}/{:.0} MB", u as f64 / 1e6, t as f64 / 1e6),
        (Some(u), None) => format!("{:.0} MB", u as f64 / 1e6),
        _ => "n/a".to_string(),
    }
}

fn gpu_power_str() -> String {
    match gpu_power_w() {
        Some(w) => format!("{w:.1} W",),
        None => "n/a".to_string(),
    }
}

fn tokenize_batch(tok: &Tokenizer, texts: &[String]) -> (Vec<i64>, usize, usize, Vec<Vec<bool>>) {
    let encs: Vec<_> = texts
        .iter()
        .map(|t| {
            tok.encode(t.as_str(), true)
                .unwrap_or_else(|e| panic!("tokenize failed: {e}"))
        })
        .collect();
    let seq = encs.iter().map(|e| e.len()).max().unwrap_or(0);
    let batch = texts.len();
    let mut ids = vec![0i64; batch * seq];
    let mut mask = vec![vec![false; seq]; batch];
    for (b, e) in encs.iter().enumerate() {
        for (s, id) in e.get_ids().iter().enumerate() {
            ids[b * seq + s] = *id as i64;
            mask[b][s] = true;
        }
    }
    (ids, batch, seq, mask)
}

fn pick_device(name: &str) -> Device {
    match name {
        // `Default::default()` here is `DeviceKind::DefaultDevice`, not a device
        // handle: the one explicit handle returned is what every tensor is
        // pinned to (the bekko probe's heterogeneous-device bug was mixing an
        // `Auto` handle with a Vulkan one).
        #[cfg(feature = "vulkan")]
        "vulkan" => {
            eprintln!("[probe] device: vulkan (CubeCL wgpu/Vulkan)");
            Device::vulkan(Default::default())
        }
        // Without the feature the Vulkan backend is not linked in at all, so a
        // request for it must fail loudly rather than silently falling back to
        // CPU and producing a "GPU" number that is really a flex number.
        #[cfg(not(feature = "vulkan"))]
        "vulkan" => panic!(
            "this binary was built without the `vulkan` feature; \
             rebuild with --features vulkan (flex-only build cannot run GPU)"
        ),
        "flex" => {
            eprintln!("[probe] device: flex (pure-Rust CPU)");
            Device::flex()
        }
        other => panic!("unknown device {other}; expected flex|vulkan"),
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        return Err("usage: probe <embed|bench> [--device flex|vulkan] [args]".into());
    }
    let mut device_name = "flex".to_string();
    let mode = args[1].as_str();
    let mut rest: Vec<String> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--device" {
            device_name = args
                .get(i + 1)
                .ok_or_else(|| "--device needs a value".to_string())?
                .clone();
            i += 2;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }

    let weights = std::env::var("GEMMA_WEIGHTS").unwrap_or_else(|_| {
        "/media/ray/data/scratch/gemma-burn/weights/model.safetensors".to_string()
    });
    let tokenizer_path = std::env::var("GEMMA_TOKENIZER").unwrap_or_else(|_| {
        "/media/ray/data/maintainance/basic-RE/egr/models/embeddinggemma-2/tokenizer.json"
            .to_string()
    });

    let device = pick_device(&device_name);
    let tok = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| format!("load tokenizer {tokenizer_path}: {e}"))?;

    let (rss0, hwm0) = mem();
    eprintln!(
        "[probe] before load: RSS {rss0:.0} MB, VmHWM {hwm0:.0} MB, VRAM {}, power {}",
        gpu_vram_str(),
        gpu_power_str()
    );

    let t_load = Instant::now();
    let model = Model::load(&weights, &device)?;
    let load_ms = t_load.elapsed().as_millis();
    let (rss1, hwm1) = mem();
    eprintln!(
        "[probe] load: {load_ms} ms; RSS {rss1:.0} MB (+{:.0}), VmHWM {hwm1:.0} MB",
        rss1 - rss0
    );

    match mode {
        // Fixture mode: emit the raw token ids, the pad mask, and the hidden
        // state after each requested layer plus the final norm. This is the
        // bisection anchor set a port is checked against, so it deliberately
        // serialises inputs and intermediates together — a fixture whose ids
        // are not recorded cannot be reproduced.
        "tap" => {
            let out_path = rest.first().ok_or("tap needs an output path")?;
            // Usage: tap <out.json> <layer,layer,...|final>
            let taps_arg = rest.get(1).cloned().ok_or("tap needs a layer list")?;
            let mut taps: Vec<usize> = Vec::new();
            for part in taps_arg.split(',') {
                let part = part.trim();
                if part == "final" {
                    taps.push(model::TAP_FINAL);
                } else {
                    taps.push(
                        part.parse::<usize>()
                            .map_err(|_| format!("bad tap index '{part}'"))?,
                    );
                }
            }

            let mut input = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut input)
                .map_err(|e| format!("read stdin: {e}"))?;
            let texts: Vec<String> = input
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.to_string())
                .collect();
            if texts.is_empty() {
                return Err("no input texts on stdin".into());
            }

            let (ids, batch, seq, mask) = tokenize_batch(&tok, &texts);
            eprintln!(
                "[probe] tap on {} texts, seq {seq}, taps {taps:?}",
                texts.len()
            );

            let mut f =
                std::fs::File::create(out_path).map_err(|e| format!("create {out_path}: {e}"))?;
            writeln!(f, "{{").map_err(|e| e.to_string())?;
            writeln!(f, "  \"model\": \"embeddinggemma-2-text-270m\",").ok();
            writeln!(f, "  \"weights\": \"jayyun98/embeddinggemma-2-text-270m\",").ok();
            writeln!(f, "  \"seq\": {seq},").ok();
            writeln!(f, "  \"batch\": {batch},").ok();
            writeln!(
                f,
                "  \"tap_layers\": [{}],",
                taps.iter()
                    .map(|t| if *t == model::TAP_FINAL {
                        "\"final\"".to_string()
                    } else {
                        t.to_string()
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            )
            .ok();

            // Inputs, so the fixture is reproducible without re-tokenising.
            writeln!(f, "  \"texts\": [").ok();
            for (i, t) in texts.iter().enumerate() {
                let esc = t.replace('\\', "\\\\").replace('"', "\\\"");
                let sep = if i + 1 == texts.len() { "" } else { "," };
                writeln!(f, "    \"{esc}\"{sep}").ok();
            }
            writeln!(f, "  ],").ok();
            writeln!(f, "  \"input_ids\": [").ok();
            for b in 0..batch {
                let row: Vec<String> = ids[b * seq..(b + 1) * seq]
                    .iter()
                    .map(|v| v.to_string())
                    .collect();
                let sep = if b + 1 == batch { "" } else { "," };
                writeln!(f, "    [{}]{sep}", row.join(",")).ok();
            }
            writeln!(f, "  ],").ok();
            writeln!(f, "  \"pad_mask\": [").ok();
            for b in 0..batch {
                let row: Vec<String> = mask[b]
                    .iter()
                    .map(|v| {
                        if *v {
                            "true".to_string()
                        } else {
                            "false".to_string()
                        }
                    })
                    .collect();
                let sep = if b + 1 == batch { "" } else { "," };
                writeln!(f, "    [{}]{sep}", row.join(",")).ok();
            }
            writeln!(f, "  ],").ok();
            writeln!(f, "  \"taps\": [").ok();

            let mut first = true;
            for b in 0..batch {
                let row_ids: Vec<i64> = ids[b * seq..(b + 1) * seq].to_vec();
                let ids_t: Tensor<2, Int> =
                    Tensor::from_data(TensorData::new(row_ids, [1, seq]), &device);
                let (_emb, layer_taps) = model.forward_tap(ids_t, &[mask[b].clone()], &taps)?;
                for (idx, data, dims) in layer_taps {
                    let name = if idx == model::TAP_FINAL {
                        "final".to_string()
                    } else {
                        format!("layer{idx}")
                    };
                    let vals: Vec<String> = data.iter().map(|v| format!("{v:.9}")).collect();
                    let sep = if first { "" } else { "," };
                    writeln!(
                        f,
                        "    {{\"batch\":{b},\"name\":\"{name}\",\"dims\":[{}],\"data\":[{}]}}{sep}",
                        dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                        vals.join(",")
                    )
                    .ok();
                    first = false;
                }
            }
            writeln!(f, "  ]").ok();
            writeln!(f, "}}").ok();
            let (rss2, hwm2) = mem();
            eprintln!("[probe] after tap: RSS {rss2:.0} MB, VmHWM {hwm2:.0} MB, load {load_ms} ms");
        }
        "embed" => {
            // One text per line on stdin; prints one JSON object per text with
            // the 768-d vector, so the ORT side can be compared offline.
            let out_path = rest.first().ok_or("embed needs an output path")?;
            let mut input = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut input)
                .map_err(|e| format!("read stdin: {e}"))?;
            let texts: Vec<String> = input
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.to_string())
                .collect();
            if texts.is_empty() {
                return Err("no input texts on stdin".into());
            }
            eprintln!(
                "[probe] embedding {} texts (unbatched, one forward each)",
                texts.len()
            );

            let (ids, batch, seq, mask) = tokenize_batch(&tok, &texts);
            let mut rows: Vec<Vec<f32>> = Vec::new();
            // One text per forward: padding would perturb the result via the
            // mask, and the gate compares single texts against ORT anyway.
            for b in 0..batch {
                let row_ids: Vec<i64> = ids[b * seq..(b + 1) * seq].to_vec();
                let ids_t: Tensor<2, Int> =
                    Tensor::from_data(TensorData::new(row_ids, [1, seq]), &device);
                let out = model.forward(ids_t, &[mask[b].clone()])?;
                let data = out.into_data();
                let vals: Vec<f32> = data
                    .try_to_vec::<f32>()
                    .map_err(|e| format!("decode embedding: {e}"))?;
                rows.push(vals);
            }

            let mut f =
                std::fs::File::create(out_path).map_err(|e| format!("create {out_path}: {e}"))?;
            writeln!(f, "{{\"seq\":{seq},\"embeddings\":[").map_err(|e| e.to_string())?;
            for (i, r) in rows.iter().enumerate() {
                let vals: Vec<String> = r.iter().map(|v| format!("{v:.9}")).collect();
                let sep = if i + 1 == rows.len() { "" } else { "," };
                writeln!(f, "[{}]{}", vals.join(","), sep).map_err(|e| e.to_string())?;
            }
            writeln!(f, "]}}").map_err(|e| e.to_string())?;
            let (rss2, hwm2) = mem();
            eprintln!(
                "[probe] after embed: RSS {rss2:.0} MB, VmHWM {hwm2:.0} MB, load {load_ms} ms"
            );
        }
        "bench" => {
            // Shapes are (rows, tokens). The quick shape egr actually issues is
            // 32x160; 32x700 is the indexing shape; 8x700 is a small index batch.
            let shapes: Vec<(usize, usize)> = if rest.is_empty() {
                vec![(32, 160), (32, 700), (8, 700)]
            } else {
                rest.iter()
                    .map(|s| {
                        let (a, b) = s.split_once('x').ok_or_else(|| format!("bad shape {s}"))?;
                        Ok::<(usize, usize), String>((
                            a.parse().map_err(|_| format!("bad rows in {s}"))?,
                            b.parse().map_err(|_| format!("bad len in {s}"))?,
                        ))
                    })
                    .collect::<Result<_, _>>()?
            };

            // Warmup + the 1x160 single-request footprint point. Mirror gate:
            // this must come before the batch sweep so the "after one 1x160"
            // reading is not contaminated by batch scratch buffers.
            let mk = |rows: usize, seq: usize| -> (Tensor<2, Int>, Vec<Vec<bool>>) {
                let ids = vec![100i64; rows * seq];
                let ids = Tensor::from_data(TensorData::new(ids, [rows, seq]), &device);
                (ids, vec![vec![true; seq]; rows])
            };

            {
                let (ids, mask) = mk(1, 160);
                let out = model.forward(ids, &mask)?;
                let _ = out.into_data();
                let (rss, hwm) = mem();
                eprintln!(
                    "[point] 1x160: RSS {rss:.0} MB, VmHWM {hwm:.0} MB, VRAM {}, power {}",
                    gpu_vram_str(),
                    gpu_power_str()
                );
            }
            {
                let (ids, mask) = mk(32, 160);
                let out = model.forward(ids, &mask)?;
                let _ = out.into_data();
                let (rss, hwm) = mem();
                eprintln!(
                    "[point] 32x160: RSS {rss:.0} MB, VmHWM {hwm:.0} MB, VRAM {}, power {}",
                    gpu_vram_str(),
                    gpu_power_str()
                );
            }

            // Timed runs. Three reps, report the median-ish middle and min: the
            // first rep after a shape change pays allocator and (for Vulkan)
            // pipeline warmup.
            for (rows, seq) in shapes {
                let (ids, mask) = mk(rows, seq);
                let mut times = Vec::new();
                for _ in 0..3 {
                    let t = Instant::now();
                    let out = model.forward(ids.clone(), &mask)?;
                    let _ = out.into_data();
                    times.push(t.elapsed().as_secs_f64());
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let best = times[0];
                let mid = times[1];
                let tokens = (rows * seq) as f64;
                let (rss, hwm) = mem();
                let cost = rows * seq * seq;
                // Honesty label. egr's shipped path caps attention units at 1e6
                // (src/embedder.rs, cost = rows * max^2), so 32x700 (15.7M) and
                // 8x700 (3.9M) are not shapes egr ever issues — it splits them
                // to 2 rows. Labeling them stops a stress number being read as
                // an egr workload number.
                let policy = if cost <= 1_000_000 {
                    "egr-policy"
                } else {
                    "OFF-POLICY (>1M units)"
                };
                eprintln!(
                    "[bench] {rows}x{seq}: best {:.1} ms ({:.0} us/tok, {:.0} tok/s), mid {:.1} ms; \
                     RSS {rss:.0} MB, VmHWM {hwm:.0} MB, VRAM {}, power {} [{policy}, cost {cost}]",
                    best * 1000.0,
                    best * 1e6 / tokens,
                    tokens / best,
                    mid * 1000.0,
                    gpu_vram_str(),
                    gpu_power_str()
                );
            }
        }
        other => return Err(format!("unknown mode {other}; expected embed|bench")),
    }

    let (rss_end, hwm_end) = mem();
    eprintln!(
        "[probe] exit: RSS {rss_end:.0} MB, VmHWM {hwm_end:.0} MB, VRAM {}, power {}",
        gpu_vram_str(),
        gpu_power_str()
    );
    Ok(())
}
