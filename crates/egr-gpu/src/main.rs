//! `egr-gpu` — the inference daemon, and the only artifact that links burn.
//!
//! Two modes, one reason: everything that needs a model forward lives HERE, so
//! the front end (`egr`) never links CubeCL/wgpu/ORT-for-burn (docs/ARCH-BUILD.md).
//!
//!   - `serve` — the long-lived daemon: one socket, lazily loaded residents,
//!     one serial queue (SPEC §2.1). `egr serve` EXECS this with its own argv
//!     forwarded, so the two binaries parse the same flags and the user's
//!     `serve` is unchanged.
//!   - `--oneshot` — one `Score` or `Embed` request on stdin, one response on
//!     stdout, then exit. The front end's fallback when no daemon answers:
//!     `egr quick` keeps answering with no daemon and without burn in its own
//!     binary, and a Python front end can embed with no daemon at all.
//!   - `--check-burn` — the numerics gate, which loads two runtimes in one
//!     process by design; that process is this one.
//!
//! Exit codes are `egr`'s (SPEC §7.4): 0 success (including "a daemon was
//! already running"), 1 command failure, 2 usage.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use egr_core::backend;
use egr_core::commands;
use egr_core::config::Config;
use egr_core::flags::{GlobalFlags, ServeCli};

#[derive(Parser)]
#[command(
    name = "egr-gpu",
    version,
    about = "egr inference daemon: serve, one-shot requests, numerics gates"
)]
struct GpuCli {
    /// Answer ONE `Score` or `Embed` request on stdin, write the reply on
    /// stdout, exit. The front end spawns this when no daemon answers (no
    /// socket, no lifetime, no state).
    #[arg(long, global = true)]
    oneshot: bool,

    /// Print the Vulkan probe verdict and exit: 0 with a usable adapter, 1 with
    /// the reason on stderr. The front end cannot probe in-process (it links no
    /// wgpu), so `RuntimeKind::resolved_embedder` asks this binary whether a
    /// FRESH index can be built on burn. Hidden: a mechanism, not a user knob.
    #[arg(long, global = true, hide = true)]
    probe_gpu: bool,

    // The same global flags `egr` has, because `egr serve` forwards its argv
    // here verbatim. One definition (`egr_core::flags`), not two.
    #[command(flatten)]
    flags: GlobalFlags,

    #[command(subcommand)]
    cmd: Option<GpuCmd>,
}

#[derive(Subcommand)]
enum GpuCmd {
    /// Run the model daemon (SPEC §2.1, §7.0).
    Serve(ServeCli),
}

fn main() -> Result<()> {
    // ONE link from core to the burn/CubeCL crates. Before argv is parsed and
    // before any command can resolve a runtime, so no seat sees a half-installed
    // process. A second install is a bug and is reported.
    if let Err(e) = egr_gpu::install() {
        eprintln!("backend: {e:#}");
        std::process::exit(1);
    }
    let wants_json = std::env::args().any(|a| a == "--json");
    // An argument error must be machine-readable too (constraint 10) — clap
    // exits the process itself otherwise, with plain text.
    let cli = match GpuCli::try_parse() {
        Ok(c) => c,
        Err(e) => {
            if wants_json {
                println!(
                    "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                    commands::json_str(&e.to_string()),
                    commands::json_str("fix the arguments; see `egr serve --help`")
                );
                std::process::exit(2);
            }
            e.exit();
        }
    };
    if wants_json && !cli.oneshot {
        // NOT under `--oneshot`: that mode's stdout is a frame stream, and a
        // panic envelope written into it would reach the parent as a truncated
        // frame. The child's failure is reported by the parent instead, with
        // this process's stderr (inherited) above it.
        commands::install_json_panic_hook();
    }
    // SAFETY: single-threaded, before any model or worker thread exists.
    unsafe { cli.flags.apply_process_env() };

    // The probe mode, before config resolution: it answers one question about
    // the machine and must not be perturbed by a project's `.egr.toml`.
    if cli.probe_gpu {
        return match egr_gpu::gpu::probe() {
            Ok(()) => Ok(()),
            Err(why) => Err(anyhow::anyhow!(why)),
        };
    }

    // SETTINGS BEFORE the mode branches: a `--oneshot` child must honour
    // `--max-tokens`/`--threads`/`--infer-runtime` too, or a caller that names
    // one gets a knob that quietly does nothing (the bug class `--embedder`
    // under the default judge was). The parent already resolved the same
    // tiers, so this is usually a second application of the same answers.
    let cfg = resolve_config(&cli.flags, !cli.oneshot)?;

    if cli.oneshot {
        return egr_core::daemon::oneshot::serve_stdio();
    }

    // `--check-burn` is a whole-process MODE, not a command over a root: it
    // loads two runtimes in one process, the only way to compare them on
    // identical input. The daemon must not serve one side of the comparison.
    if let Some(mode) = cli.flags.check_burn.as_deref() {
        // SAFETY: single-threaded, before any embedder exists.
        unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
        return egr_gpu::check_burn(mode, cli.flags.json);
    }
    match cli.cmd {
        Some(GpuCmd::Serve(args)) => {
            // `serve`'s exit code is a value, not an error: a second `serve`
            // finding a live daemon is success. Printed/raised through the same
            // envelope `egr` uses, because this process IS the user's `egr
            // serve` (it was exec'd).
            let code = match egr_core::daemon::run(
                egr_core::daemon::ServeArgs {
                    detach: args.detach && !args.stop,
                    idle_s: args.idle,
                    stop: args.stop,
                    stop_all: args.all,
                    socket: backend::socket_override(args.socket.as_deref()),
                    json: cli.flags.json,
                    no_warm: args.no_warm,
                },
                cli.flags.quiet,
            ) {
                Ok(code) => code,
                Err(e) => {
                    if cli.flags.json {
                        commands::print_error_json(&e);
                    }
                    return Err(e);
                }
            };
            // `cfg` is dropped here: the daemon reads its settings from the
            // environment `apply` wrote, not from this value.
            drop(cfg);
            std::process::exit(code);
        }
        None => commands::usage_fail(
            cli.flags.json,
            &anyhow::anyhow!(
                "a mode is required: `serve` (the daemon), `--oneshot` (one score \
                 or embed request) or `--check-burn <mode>`"
            ),
        ),
    }
}

/// The three-tier settings resolution, in the order `egr` uses: project/user
/// config, then environment, then flags, then `apply` into the process
/// environment that the backend modules read.
///
/// A rejected flag VALUE is usage (exit 2), exactly as in the front end — this
/// binary can be run directly, so it must not accept a value `egr` rejects.
fn resolve_config(flags: &GlobalFlags, announce: bool) -> Result<Config> {
    let cwd = match flags.root.clone() {
        Some(r) => r,
        None => std::env::current_dir().context("read the working directory")?,
    }
    .canonicalize()
    .with_context(|| {
        format!(
            "--root not accessible: {}",
            flags
                .root
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(cwd)".into())
        )
    })?;
    let mut cfg = Config::load(&cwd)?;
    // Report where settings came from — a silent config file is a silent lie
    // when a user wonders why a backend changed. Same rule as the front end,
    // and NOT repeated under `--oneshot`: the parent already said it once.
    if announce && !cfg.sources.is_empty() && !commands::quiet() {
        let list: Vec<String> = cfg.sources.iter().map(|p| p.display().to_string()).collect();
        eprintln!("config: {}", list.join(", "));
    }
    if let Err(e) = flags.apply_to_config(&mut cfg) {
        commands::usage_fail(flags.json, &e);
    }
    // SAFETY: single-threaded; no embedder or worker exists yet.
    unsafe { cfg.apply() };
    Ok(cfg)
}
