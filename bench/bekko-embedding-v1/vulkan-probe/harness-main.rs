pub mod model {
    include!(concat!(env!("OUT_DIR"), "/model/model.rs"));
}

fn main() {
    use burn::tensor::{Device, Int, Tensor};
    use std::time::Instant;
    let device = Device::vulkan(Default::default());
    println!("device: {device:?}");
    let t0 = Instant::now();
    let m = model::Model::from_file(
        "/tmp/opencode/burn-bekko/target/release/build/burn-import-204399547f1855e6/out/model/model.bpk",
        &device,
    );
    println!("load: {:?}", t0.elapsed());

    // warmup
    let ids = Tensor::<2, Int>::zeros([2, 64], &device);
    let mask = Tensor::<2, Int>::ones([2, 64], &device);
    let _ = m.forward(ids, mask);
    println!("warmup done");

    for (rows, len) in [
        (32usize, 700usize),
        (32, 512),
        (32, 128),
        (8, 700),
        (28, 160),
    ] {
        let ids = Tensor::<2, Int>::zeros([rows, len], &device);
        let mask = Tensor::<2, Int>::ones([rows, len], &device);
        let t = Instant::now();
        let out = m.forward(ids, mask);
        let _ = out.clone().into_data();
        println!(
            "{rows}x{len}: {:?} ({:.0} us/tok)",
            t.elapsed(),
            t.elapsed().as_micros() as f64 / (rows * len) as f64
        );
    }
    fn rss_mb() -> f64 {
        let s = std::fs::read_to_string("/proc/self/status").unwrap();
        for l in s.lines() {
            if let Some(r) = l.strip_prefix("VmRSS:") {
                return r
                    .trim()
                    .split_whitespace()
                    .next()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap()
                    / 1024.0;
            }
        }
        0.0
    }
    println!("system RSS after bench: {:.0} MB", rss_mb());
    // give rocm-top/monitor time is external; we poll amdgpu VRAM from sysfs before exit
    let vram = std::fs::read_to_string("/sys/class/drm/card0/device/mem_info_vram_used")
        .unwrap_or_default();
    println!("VRAM used at exit: {} bytes", vram.trim());
}
