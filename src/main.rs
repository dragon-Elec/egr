//! egr — embedding grep: semantic search for anything text-shaped.
//!
//! Error-handling contract (review 2026-11-09, second-pass finding):
//! every fallible operation either (a) propagates via `?`, or
//! (b) is counted into a named telemetry category that the command
//! reporting line must surface. No `.ok()`, no silenced `.flatten()`,
//! no `let _ =` on Results. Silent successes are spec violations.

use anyhow::{Context, Result};
use clap::Parser;

use cli::{Cli, Cmd};

use egr_core::{commands, config, quick};
use egr_core::commands::{
    Detail, cmd_drop, cmd_index, cmd_quick, cmd_search, cmd_status, cmd_status_fleet, cmd_verify,
    json_str, parse_detail, resolve_judge, resolve_knobs, resolve_locator,
};

fn main() -> Result<()> {
    // The burn backend used to be installed here (`egr_gpu::install()`). The
    // front end no longer links that crate: it is the 179 MB artifact and the
    // 9m55s release edit (docs/ARCH-BUILD.md). `serve` and `--check-burn` EXEC
    // `egr-gpu`, which installs the backend in the process that needs it — see
    // `exec_gpu`.
    // `Cli::parse()` exits the process itself on bad argv (clap's behaviour)
    // and its message is plain text. That is fine for a human and hostile to
    // an agent that asked for --json. Detect --json from raw argv first so
    // even an argument error can come back as JSON.
    //
    // NOTE: `main`'s `Result` exit path is exit 1 (anyhow). Every usage-class
    // failure (rejected flag name OR value) goes through `usage_fail` below,
    // which exits 2 — the exit-code taxonomy is not derivable from `main`'s
    // signature alone; the discipline is "never `?` a usage-class check".
    let wants_json = std::env::args().any(|a| a == "--json");
    // BACKSTOP, not the fix (constraint 10). A panic anywhere in the process —
    // including cubecl's `expect("Unable to acquire wgpu device")`, which runs on
    // ITS worker thread and so cannot be caught by `catch_unwind` — would
    // otherwise exit 101 with empty stdout. The named refusals
    // (`burn_device::NoAdapter`, `residents::permanent`) are the fix; this only
    // guarantees a `--json` caller is never answered with silence.
    if wants_json {
        commands::install_json_panic_hook();
    }
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(e) => {
            if wants_json {
                println!(
                    "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                    json_str(&e.to_string()),
                    json_str("fix the arguments; see `egr --help`")
                );
                std::process::exit(2);
            }
            // Not a --json call: clap's own rendering (help/version/errors).
            e.exit();
        }
    };
    // When --json was requested, errors must ALSO be machine-readable on
    // stdout. An agent that pipes stdout (the normal pattern: `egr … --json
    // 2>/dev/null`) previously got an empty stream plus exit 1, with the
    // reason unreachable — it could only guess. Now it gets
    // {"error": {...}} and can act on `hint`.
    let json_errors = cli.flags.json;
    // Three flags ride environment variables rather than `Config` (no
    // config-file form, by design: `limits.rs` explains why an escape hatch
    // must not be persistable). One implementation, shared with `egr-gpu`,
    // because `serve` execs it with this argv forwarded.
    // SAFETY: single-threaded at this point, before any embedder, walker or
    // daemon thread exists.
    unsafe { cli.flags.apply_process_env() };
    // `serve` and `--check-burn` BELONG to the other binary: `serve` is the
    // daemon (it loads models and holds them) and `--check-burn` loads two
    // runtimes in one process on purpose. Both are `egr-gpu`, and this process
    // replaces itself with it, argv forwarded verbatim, BEFORE doing any work
    // of its own — so the child's exit code, stdout and stderr are the user's,
    // and no config is resolved twice.
    //
    // Exec rather than spawn+wait: a daemon must outlive its caller (`--detach`
    // is the detach) and a foreground `serve` must own the terminal, which is
    // exactly what `exec` gives and what a wrapper would have to re-implement.
    if cli.flags.check_burn.is_some() || matches!(cli.cmd.as_ref(), Some(Cmd::Serve(_))) {
        if let Err(e) = exec_gpu() {
            // Constraint 10: a --json caller gets one object, never silence.
            if json_errors {
                commands::print_error_json(&e);
            }
            return Err(e);
        }
    }
    // U2/U3: canonicalize the root ONCE, at the boundary. Every path
    // comparison in the codebase (walk exclusion, --path scope, drop
    // candidates, prune prefix) is form-sensitive; a relative --root produced
    // the "N of N+2" anomaly under `--root .` because `./egr` vs absolute
    // walk paths never matched. One canonicalization kills the class.
    //
    // Root is resolved BEFORE config load because the project config lives at
    // <root>/.egr.toml.
    let root_explicit = cli.flags.root.is_some();
    // Cloned once: the closure below must not borrow `cli.flags` while the
    // value it formats has been moved out of it.
    let root_flag = cli.flags.root.clone();
    let cwd = match root_flag.clone() {
        Some(r) => r,
        None => std::env::current_dir()?,
    }
    .canonicalize()
    .with_context(|| {
        format!(
            "--root not accessible: {}",
            root_flag
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(cwd)".into())
        )
    })
    .inspect_err(|e| {
        if json_errors {
            let full = format!("{e:#}");
            println!(
                "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                json_str(&full),
                json_str("check the path exists and is readable")
            );
        }
    })?;

    // ---- three-tier settings resolution (SPEC §5) -------------------------
    // 1. config file (user, then project)  2. environment  3. CLI flags.
    // Everything converges on one `Config` so there is no second system that
    // can drift, and every knob has exactly one precedence rule.
    let mut cfg = match config::Config::load(&cwd) {
        Ok(c) => c,
        Err(e) => {
            if json_errors {
                let full = format!("{e:#}");
                println!(
                    "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                    json_str(&full),
                    json_str("fix the config file (see egr --help / docs)")
                );
            }
            return Err(e);
        }
    };
    // Report where settings came from — a silent config file is a silent lie
    // when a user wonders why a backend changed.
    if !cfg.sources.is_empty() && std::env::var_os("EGR_QUIET").is_none() {
        let list: Vec<String> = cfg
            .sources
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        eprintln!("config: {}", list.join(", "));
    }
    // `cfg.apply()` below overwrites `EGR_EMBEDDER`; `quick` must tell a
    // persisted export from a flag typed at this call.
    let embedder_env_raw = std::env::var("EGR_EMBEDDER").ok();

    // Tier 3 overrides, in one shared implementation: `egr-gpu` parses the
    // same flags (this argv is forwarded to it by `exec_gpu`), so the
    // validation and the messages live in `flags::GlobalFlags`.
    let mut flag_err: Option<anyhow::Error> = None;
    if let Err(e) = cli.flags.apply_to_config(&mut cfg) {
        flag_err = Some(e);
    }
    match cli.cmd.as_ref() {
        None => {}
        Some(Cmd::Index {
            chunk_max_chars,
            doc_title,
            force,
            dry_run,
            ..
        }) => {
            // §2.9 (destructive intent is never guessed): `--force` exists to
            // wipe an index and `--dry-run` writes nothing, so together they
            // are a request with no meaning. Accepting it would teach the
            // caller that a dry run validated their wipe.
            if *force && *dry_run {
                flag_err.get_or_insert_with(|| {
                    anyhow::anyhow!("--force has nothing to wipe under --dry-run (drop one of them)")
                });
            }
            if let Some(n) = chunk_max_chars {
                let clamped = (*n).clamp(500, 20_000);
                if clamped != *n {
                    eprintln!("warning: --chunk-max-chars clamped to {clamped}");
                }
                cfg.chunk_max_chars = Some(clamped);
            }
            if let Some(m) = doc_title {
                match config::DocTitle::parse_public(m) {
                    Some(d) => cfg.doc_title = Some(d),
                    None => {
                        flag_err.get_or_insert_with(|| {
                            anyhow::anyhow!("--doc-title must be none, file or parent (got '{m}')")
                        });
                    }
                }
            }
        }
        Some(Cmd::Search {
            vector_weight,
            lexical_weight,
            query_task,
            ..
        }) => {
            if let Some(w) = vector_weight {
                // SPEC §2.6: clamp with a VISIBLE warning. This was a silent
                // clamp before v0.7.1 while the spec promised a warning —
                // a caller tuning fusion had no way to know 9 meant 4.
                let clamped = w.clamp(0.0, 4.0);
                if clamped != *w {
                    eprintln!("warning: --vector-weight clamped {w} -> {clamped}");
                }
                cfg.vector_weight = Some(clamped);
            }
            if let Some(w) = lexical_weight {
                let clamped = w.clamp(0.0, 4.0);
                if clamped != *w {
                    eprintln!("warning: --lexical-weight clamped {w} -> {clamped}");
                }
                cfg.lexical_weight = Some(clamped);
            }
            if let Some(t) = query_task {
                cfg.query_task = Some(t.clone());
            }
        }
        _ => {}
    }
    if let Some(e) = flag_err {
        // A rejected flag VALUE is the same class of mistake as a rejected
        // flag NAME: usage, exit 2 (SPEC §7.4 taxonomy since v0.7.1). These
        // used to fall through to the command-failure exit (1), which
        // misrouted agents that branch on "exit 2 = my invocation was
        // malformed, fix and retry".
        commands::usage_fail(json_errors, &e);
    }
    // SAFETY: single-threaded; no embedder or walker exists yet. The backend
    // modules read their settings from the environment, which keeps them free
    // of a config dependency and testable in isolation.
    unsafe { cfg.apply() };

    // `--check-burn` never reaches here: it was exec'd into `egr-gpu` at the
    // top, because it loads two runtimes in one process by design.
    let Some(cmd) = cli.cmd else {
        // No subcommand and no mode: the invocation is malformed. Exit 2 (SPEC
        // §7.4) rather than printing help on the failure path.
        commands::usage_fail(json_errors, &anyhow::anyhow!("a subcommand is required"));
    };

    match cmd {
        Cmd::Index {
            path,
            force,
            no_ignore,
            dry_run,
            ..
        } => {
            // Default root for `index` is the TARGET itself, always.
            // "index this folder" means "that folder's index lives in that
            // folder" — the only rule that makes a later
            // `search --root <that folder>` work. Using the cwd made
            // `cd /tmp && egr index /tmp/opencode/rx` write /tmp/egr and
            // then `search --root /tmp/opencode/rx` found nothing.
            let root = if root_explicit {
                cwd
            } else {
                let t = path.canonicalize().unwrap_or_else(|_| path.clone());
                if t.is_dir() {
                    t
                } else {
                    t.parent().map(|p| p.to_path_buf()).unwrap_or(t)
                }
            };
            cmd_index(&root, &path, force, cli.flags.json, no_ignore, dry_run)
        }
        Cmd::Search {
            query,
            path,
            k,
            detail,
            show,
            per_file,
            ..
        } => {
            // --detail is flag-value validation: reject at dispatch with the
            // usage class (exit 2, SPEC §7.4) instead of letting it flow to
            // the command-failure path (exit 1).
            let level = match parse_detail(&detail) {
                Ok(l) => l,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            // --show is a deprecated alias for --detail full; it wins when
            // both are given (the more explicit ask).
            if show {
                eprintln!(
                    "warning: --show is deprecated; use --detail full (snippet adds a 160-char match line per hit)"
                );
            }
            let level = if show { Detail::Full } else { level };
            cmd_search(&cwd, &query, path.as_deref(), k, level, per_file, cli.flags.json)
        }
        Cmd::Quick {
            query,
            path,
            k,
            detail,
            per_file,
            fast,
            budget,
            max_bytes,
            no_ignore,
            rerank_slice_words,
            union_cap,
            static_depth,
            bm25_quota,
            judge,
            locator,
        } => {
            // Same class of validation as `search`'s flags: a nonpositive
            // --budget or --max-bytes is a malformed invocation, exit 2
            // (SPEC §7.4). cmd_quick keeps its own guards for non-argv
            // callers; this arm is the argv path.
            if budget <= 0.0 {
                commands::usage_fail(
                    json_errors,
                    &anyhow::anyhow!("--budget must be > 0 (got {budget})"),
                );
            }
            if max_bytes == 0 {
                commands::usage_fail(json_errors, &anyhow::anyhow!("--max-bytes must be > 0 (got 0)"));
            }
            let level = match parse_detail(&detail) {
                Ok(l) => l,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            // The four ranking knobs are flag-value validation too: a bad
            // value (negative slice, out-of-range cap, `0` depth, junk) is a
            // malformed invocation, exit 2 (SPEC §7.4) — NOT the
            // command-failure exit 1. Resolved here so `cmd_quick` receives
            // validated values and non-argv callers (tests) get the same
            // guards via the same `resolve_knobs`.
            let (rerank_slice_words, overrides) = match resolve_knobs(
                rerank_slice_words,
                union_cap,
                static_depth,
                bm25_quota,
            ) {
                Ok(v) => v,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            let (judge, judge_explicit) = match resolve_judge(judge.as_deref()) {
                Ok(j) => j,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            let locator = match resolve_locator(locator.as_deref()) {
                Ok(l) => l,
                Err(e) => commands::usage_fail(json_errors, &e),
            };
            // See `quick::embedder_scope` for the rule and its evidence.
            quick::embedder_scope::check(
                cli.flags.embedder.as_deref(),
                embedder_env_raw.as_deref(),
                cfg.backend,
                judge,
                judge_explicit,
                fast,
                cli.flags.json,
            );
            cmd_quick(
                &query,
                &path,
                k,
                level,
                per_file,
                fast,
                budget,
                max_bytes,
                no_ignore,
                rerank_slice_words,
                overrides,
                judge,
                judge_explicit,
                locator,
                cli.flags.json,
            )
        }
        Cmd::Status { fleet, check } => {
            if fleet {
                cmd_status_fleet(cli.flags.json)
            } else {
                cmd_status(&cwd, cli.flags.json, check)
            }
        }
        Cmd::Drop { path, all } => cmd_drop(&cwd, path.as_deref(), all, cli.flags.json),
        Cmd::Verify(a) => {
            // A citation that is not `PATH:LINE` is a malformed invocation, so
            // it takes the usage class (exit 2, SPEC §7.4) — the same rule as
            // `--detail`, not the command-failure exit a read error earns.
            let ok = a
                .path_line
                .rsplit_once(':')
                .is_some_and(|(_, l)| l.trim().parse::<usize>().is_ok());
            if !ok {
                commands::usage_fail(
                    json_errors,
                    &anyhow::anyhow!(
                        "verify needs a PATH:LINE citation (got '{}') — e.g. src/main.rs:42",
                        a.path_line
                    ),
                );
            }
            cmd_verify(&cwd, &a.path_line, &a.quote, cli.flags.json)
        }
        // UNREACHABLE: `serve` was exec'd into `egr-gpu` before the config was
        // even loaded (see `exec_gpu`). Kept as an arm so the match stays
        // exhaustive and a future edit cannot silently drop the subcommand.
        Cmd::Serve(_) => {
            unreachable!("`serve` is dispatched by exec_gpu before this match")
        }
    }
    .inspect_err(|e| {
        if json_errors {
            // One renderer, shared with `egr-gpu` (a bind refusal raised in the
            // daemon must produce the same object as one raised here).
            commands::print_error_json(e);
        }
    })
}

/// Replace this process with the `egr-gpu` binary, forwarding argv verbatim.
///
/// Verbatim is the point: `egr serve --idle 60 --socket P` becomes `egr-gpu
/// serve --idle 60 --socket P` with no re-serialisation, so a flag added or
/// changed on the `serve` surface needs no edit here. It works because both
/// binaries parse the SAME `GlobalFlags`/`ServeCli` (`egr_core::flags`).
///
/// `exec`, not spawn-and-wait: the daemon outlives its caller, owns the
/// terminal in the foreground case, and its exit code IS the user's. The one
/// failure mode is a missing binary, which is named with the command that
/// builds it (`daemon::binary::path`).
fn exec_gpu() -> Result<()> {
    use std::os::unix::process::CommandExt;
    let bin = egr_core::daemon::binary::path()?;
    let argv: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let err = std::process::Command::new(&bin).args(&argv).exec();
    Err(anyhow::Error::new(err)).with_context(|| format!("exec {}", bin.display()))
}

// `cli` stays here: it is the argv surface, and nothing below this crate
// parses argv.
mod cli;
