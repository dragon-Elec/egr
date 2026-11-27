//! The argv surface BOTH binaries parse: `egr` (the front end) and `egr-gpu`
//! (the daemon holding burn).
//!
//! Why it lives here rather than in the front end: `egr serve` EXECS `egr-gpu`
//! with its own argv forwarded verbatim (see `main.rs`). A flag that exists on
//! one side and not the other therefore fails with clap's `unexpected
//! argument` at the worst possible moment — inside a client's auto-spawn — so
//! there is one definition of the global flags and one definition of what they
//! do to `Config`. `commands::VerifyArgs` already set this precedent: an argv
//! TYPE may live in core even though argv PARSING belongs to a binary.
//!
//! The doc comments here ARE the `--help` text; they were moved verbatim.

use anyhow::Result;
use clap::Args;
use std::path::PathBuf;

use crate::config::{Backend, Config, DocTitle};
use crate::infer::RuntimeKind;
use crate::limits;

/// Every `global = true` flag of the `egr` CLI, in argv order.
#[derive(Args, Clone, Debug)]
pub struct GlobalFlags {
    /// Index root (default: for `index`, the target itself; otherwise the cwd).
    /// Chunks live in <root>/egr/.
    #[arg(long, global = true)]
    pub root: Option<PathBuf>,

    /// Machine-readable JSON on stdout (agent/MCP paths). Human telemetry
    /// stays on stderr so pipelines can consume stdout safely.
    #[arg(long, global = true)]
    pub json: bool,

    /// Suppress the `embedder: … (auto: …)` line and other status chatter.
    #[arg(long, global = true)]
    pub quiet: bool,

    // ---- session-scoped override knobs (SPEC §5 tier 3) ---------------------
    // These set the same variables the probe harness uses, so an ablation is
    // `egr --embedder gemma search …` instead of `EGR_EMBEDDER=gemma egr …`.
    // A flag always wins over the environment. Nothing is persisted: the next
    // invocation without the flag is back to the config default.
    /// Force an embedding backend: stub | gemma | f2llm (default: auto).
    #[arg(long, global = true, value_name = "NAME")]
    pub embedder: Option<String>,

    /// Which inference runtime executes the forward: ort | burn (default: the
    /// index's recorded runtime; a fresh index prefers burn when this box can
    /// run it). The burn arm lives in the `egr-gpu` binary, which `egr` execs;
    /// there is no build flag on the front end. Asking for burn with no usable
    /// Vulkan adapter is a loud error naming the adapter — burn has no CPU
    /// device, ORT owns that seat. The runtime is NOT part of the index's model
    /// identity: same weights and ceremony ⇒ same `model_id`. It IS recorded in
    /// the index (`meta.runtime`), and a contradicting pin is refused rather
    /// than mixed (ADR-001 §8 covers the numerics).
    #[arg(long, global = true, value_name = "RT")]
    pub infer_runtime: Option<String>,

    /// ONNX intra-op threads (default: half the cores, capped at 8).
    #[arg(long, global = true, value_name = "N")]
    pub threads: Option<usize>,

    /// Attention-unit budget, batch_rows × max_len² (default 1_000_000).
    /// Lower it to cap peak RAM on long chunks.
    #[arg(long, global = true, value_name = "UNITS")]
    pub attention_units: Option<usize>,

    /// Per-text token cap (1..=the model's positional ceiling; default 2048).
    /// A text over the cap is REFUSED with the arithmetic, never silently
    /// cut, unless --allow-truncation is given. `EGR_MAX_TOKENS` is the env
    /// form. Raising it is a quadratic RAM/time decision (attention is O(S²));
    /// --attention-units bounds the batch a row is packed into, not one
    /// oversized row.
    #[arg(long, global = true, value_name = "N")]
    pub max_tokens: Option<usize>,

    /// Opt into lossy embedding: cut a text that exceeds the token cap
    /// instead of refusing, and report how many were cut (`index --json`
    /// grows a "truncated" count). Deliberately has no config-file form: an
    /// escape hatch must not be persistable by accident.
    #[arg(long, global = true)]
    pub allow_truncation: bool,

    /// Chunk overlap in lines between consecutive chunks (0..=20, default 0).
    /// A phrase straddling a chunk boundary is otherwise invisible to both
    /// chunks. Changing it changes the ceremony digest in the files-table
    /// skip key, so a re-index re-chunks without --force (0.8.0).
    #[arg(long, global = true, value_name = "N")]
    pub chunk_overlap_lines: Option<usize>,

    /// Run embedding in-process, even when `egr serve` is available.
    /// `EGR_NO_DAEMON=1` is the same request without argv (SPEC §7.0).
    #[arg(long, global = true)]
    pub no_daemon: bool,

    /// Numerics gate between runtimes: embed the probe corpus through two
    /// runtimes and report the worst cosine (ADR-001 §8 gate 1, >0.999).
    ///
    /// f2llm: `vs-ref` is the gate (f32 reference), `vs-ort` the informational
    /// int8 comparison. gemma: `gemma-vs-port` is the gate (probe reference at
    /// 768), `gemma-vs-ort` the informational q8 comparison at the 256-wide MRL
    /// slice. `gemma-bench` is the throughput/anchor probe (bench shapes, tok/s,
    /// VmHWM, and the first vector when EGR_BENCH_DUMP is set) — it is what the
    /// fused-vs-unfused null test compares across two builds of one commit.
    /// Runs in `egr-gpu` (the front end execs it), so it needs that binary
    /// beside `egr`; without it the mode fails naming the missing binary.
    /// Prints one JSON object in --json mode and exits 1 when a GATE is below
    /// tolerance.
    #[arg(long, global = true, value_name = "MODE", value_parser = ["vs-ort", "vs-ref", "gemma-vs-ort", "gemma-vs-port", "gemma-bench"])]
    pub check_burn: Option<String>,
}

/// `serve`'s flags, shared so the front end's help and the daemon it execs
/// cannot disagree about what `serve` accepts.
#[derive(Args, Clone, Debug)]
pub struct ServeCli {
    /// Detach: spawn a background daemon, wait until it answers `ping`,
    /// print its socket path and exit. Safe to run repeatedly — a second
    /// call reports the existing daemon and exits 0.
    #[arg(long)]
    pub detach: bool,
    /// Exit after this many seconds with no request (default 300; 0 =
    /// never expire).
    #[arg(long, value_name = "SECONDS", default_value_t = 300)]
    pub idle: u64,
    /// Ask the running daemon to stop. Not running is a success with a
    /// message, not an error.
    #[arg(long)]
    pub stop: bool,
    /// With --stop: stop EVERY daemon the fleet scan answers in the
    /// default socket dirs, not just this model's. Mutually exclusive
    /// with --socket (the sweep decides its own targets; --socket pins
    /// the stop to one daemon — exactly one of the two, never both).
    #[arg(long, requires = "stop", conflicts_with = "socket")]
    pub all: bool,
    /// Explicit socket path, overriding `$XDG_RUNTIME_DIR/egr/` and
    /// `/tmp/egr-<uid>/` (also settable as EGR_SOCKET for clients).
    #[arg(long, value_name = "PATH")]
    pub socket: Option<PathBuf>,
    /// Do not pre-load the judge at startup. Warming pays the scorer's
    /// load and first forward before any client connects, so the first
    /// `quick` is not 3 s slower than the second; it costs the idle
    /// daemon ~500 MB (ort) or ~455 MB of VRAM (burn).
    #[arg(long)]
    pub no_warm: bool,
}

impl GlobalFlags {
    /// The three flags that ride environment variables rather than `Config`,
    /// because they have no config-file form by design (see `limits.rs` and
    /// `config.rs`). Must run before any embedder or walker thread exists.
    ///
    /// # Safety
    /// Single-threaded at the call site, which is argv time in both binaries.
    pub unsafe fn apply_process_env(&self) {
        unsafe {
            if self.quiet {
                // --quiet is implemented by setting one env var that
                // `status_line()` checks, so there is a single definition of
                // "quiet" and the MCP layer gets the same behaviour without
                // argv (EGR_QUIET=1).
                std::env::set_var("EGR_QUIET", "1");
            }
            if self.no_daemon {
                // One definition of the predicate (`remote::disabled`),
                // reachable from argv and from the environment. The daemon
                // does not read this flag, so a daemon can never block its own
                // clients with it.
                std::env::set_var("EGR_NO_DAEMON", "1");
            }
            if self.allow_truncation {
                std::env::set_var(limits::ENV_ALLOW_TRUNCATION, "1");
            }
        }
    }

    /// Tier-3 overrides on top of file/env config — the flags that set `Config`
    /// fields rather than the environment directly.
    ///
    /// One error, the first in argv order: a rejected flag VALUE is usage
    /// (exit 2), and the caller renders it through `commands::usage_fail`.
    /// Persisted settings (`EGR_*`, `.egr.toml`) are NOT validated here; that
    /// is `Config::load`'s and the backend's job.
    pub fn apply_to_config(&self, cfg: &mut Config) -> Result<()> {
        if let Some(v) = &self.embedder {
            match Backend::parse_public(v) {
                Some(b) => cfg.backend = b,
                None => anyhow::bail!(
                    "--embedder must be one of: {} (got '{v}')",
                    crate::models::registry::cli_names()
                ),
            }
        }
        if let Some(v) = &self.infer_runtime {
            match RuntimeKind::parse_public(v) {
                Some(k) => cfg.infer_runtime = Some(k),
                None => anyhow::bail!("--infer-runtime must be ort or burn (got '{v}')"),
            }
        }
        if let Some(v) = self.threads {
            if v == 0 || v > 32 {
                anyhow::bail!("--threads must be 1..=32 (got {v})");
            }
            cfg.threads = Some(v);
        }
        if let Some(v) = self.attention_units {
            if v < 10_000 {
                anyhow::bail!(
                    "--attention-units must be >= 10000 (got {v}); smaller than one \
                     short chunk and the batcher would loop forever"
                );
            }
            cfg.attention_units = Some(v);
        }
        if let Some(v) = self.max_tokens {
            // Flag-layer bounds only: the backend may still be Auto, so the
            // REAL per-model ceiling is `limits::resolve`'s job once a model is
            // chosen. Validating against the resolved backend here still turns
            // `--embedder f2llm --max-tokens 100000` into a usage error (exit
            // 2) instead of a model-open failure.
            let ceil = match cfg.backend {
                // The stub hashes text: no tokenizer, so no per-model ceiling.
                // `resolve` warns that the variable is inert there rather than
                // refusing a value it cannot judge.
                Backend::Stub => limits::CEILING_MAX,
                b => limits::ceiling_for(b.as_str()),
            };
            if v == 0 || v > ceil {
                anyhow::bail!(
                    "--max-tokens must be 1..={ceil} for backend '{}' (got {v}) — the ceiling \
                     is that model's max_position_embeddings, and attention cost grows with \
                     the SQUARE of sequence length",
                    cfg.backend.as_str()
                );
            }
            cfg.max_tokens = Some(v);
        }
        if let Some(v) = self.chunk_overlap_lines {
            if v > 20 {
                anyhow::bail!("--chunk-overlap-lines must be 0..=20 (got {v})");
            }
            // Not routed through Config: the knob is chunker-local and read
            // straight from the environment (same pattern as EGR_QUIET). A
            // different overlap value produces different chunks; since 0.8.0 it
            // rides in the ceremony digest, so the next `index` re-chunks
            // without --force.
            // SAFETY: single-threaded, before any embedder or walker thread.
            unsafe { std::env::set_var("EGR_CHUNK_OVERLAP_LINES", v.to_string()) };
        }
        Ok(())
    }
}

/// Re-exported so a binary can name the doc-title parser without importing
/// `config` for one call. (`--doc-title` is an `index` flag, not global.)
pub fn parse_doc_title(s: &str) -> Option<DocTitle> {
    DocTitle::parse_public(s)
}
