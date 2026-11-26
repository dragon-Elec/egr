//! `f2llm-bench` — the f2llm-80M burn/Vulkan measurement harness.
//!
//! `f2llm-bench gates` runs the four numerics gates against the shipped ort
//! int8 arm; `f2llm-bench bench --arm burn|ort` runs the shape sweep. Nothing
//! here is wired into the daemon or the registry; see
//! [`egr_gpu::f2llm_bench`].

fn main() -> std::process::ExitCode {
    if let Err(e) = egr_gpu::install() {
        eprintln!("backend: {e:#}");
        return std::process::ExitCode::FAILURE;
    }
    match egr_gpu::f2llm_bench::cli(std::env::args().skip(1)) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("f2llm-bench: {e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
