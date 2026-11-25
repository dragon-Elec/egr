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

use egr_core::{backend, commands, config, daemon, infer, limits, quick};
use egr_core::commands::{
    Detail, cmd_drop, cmd_index, cmd_quick, cmd_search, cmd_status, cmd_status_fleet, cmd_verify,
    default_hint, hint_from_chain, json_str, parse_detail, resolve_judge, resolve_knobs, resolve_locator,
};

fn main() -> Result<()> {
    // ONE link from core to the heavy backend crates. It runs before argv is
    // parsed and before any command can resolve a runtime, so no seat can see
    // a half-installed process. A second install is a bug and is reported.
    if let Err(e) = egr_gpu::install() {
        eprintln!("backend: {e:#}");
        std::process::exit(1);
    }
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
        install_json_panic_hook();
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
    let json_errors = cli.json;
    // --quiet is implemented by setting one env var that `status_line()`
    // checks, so there is a single definition of "quiet" and the MCP layer
    // can get the same behaviour without argv (EGR_QUIET=1).
    if cli.quiet {
        // SAFETY: single-threaded at this point, before any embedder or
        // walker thread exists.
        unsafe { std::env::set_var("EGR_QUIET", "1") };
    }
    if cli.no_daemon {
        // Same pattern as --quiet: one definition of the predicate
        // (`remote::disabled`), reachable from argv and from the environment
        // (`EGR_NO_DAEMON=1`, which the daemon itself must not inherit in a way
        // that blocks its own clients — it does not read this flag at all).
        // SAFETY: single-threaded, before any daemon or worker exists.
        unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
    }
    if cli.allow_truncation {
        // `--max-tokens` rides the Config tiers (file/env/flag); this one
        // deliberately has no config-file form (limits.rs's module doc: an
        // escape hatch must not be persistable by accident). One definition
        // of the predicate, in `limits::allow_truncation`.
        // SAFETY: single-threaded, before any daemon or worker exists.
        unsafe { std::env::set_var(limits::ENV_ALLOW_TRUNCATION, "1") };
    }
    // U2/U3: canonicalize the root ONCE, at the boundary. Every path
    // comparison in the codebase (walk exclusion, --path scope, drop
    // candidates, prune prefix) is form-sensitive; a relative --root produced
    // the "N of N+2" anomaly under `--root .` because `./egr` vs absolute
    // walk paths never matched. One canonicalization kills the class.
    //
    // Root is resolved BEFORE config load because the project config lives at
    // <root>/.egr.toml.
    let root_explicit = cli.root.is_some();
    let cwd = match cli.root.clone() {
        Some(r) => r,
        None => std::env::current_dir()?,
    }
    .canonicalize()
    .with_context(|| {
        format!(
            "--root not accessible: {}",
            cli.root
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

    // Tier 3 overrides. Collect the first validation failure instead of bailing
    // immediately so it can go through the JSON error path.
    let mut flag_err: Option<anyhow::Error> = None;
    if let Some(v) = &cli.embedder {
        match config::Backend::parse_public(v) {
            Some(b) => cfg.backend = b,
            None => {
                flag_err.get_or_insert_with(|| {
                    anyhow::anyhow!(
                        "--embedder must be one of: {} (got '{v}')",
                        egr_core::models::registry::cli_names()
                    )
                });
            }
        }
    }
    if let Some(v) = &cli.infer_runtime {
        match infer::RuntimeKind::parse_public(v) {
            Some(k) => cfg.infer_runtime = Some(k),
            None => {
                flag_err.get_or_insert_with(|| {
                    anyhow::anyhow!("--infer-runtime must be ort or burn (got '{v}')")
                });
            }
        }
    }
    if let Some(v) = cli.threads {
        if v == 0 || v > 32 {
            flag_err.get_or_insert_with(|| anyhow::anyhow!("--threads must be 1..=32 (got {v})"));
        } else {
            cfg.threads = Some(v);
        }
    }
    if let Some(v) = cli.attention_units {
        if v < 10_000 {
            flag_err.get_or_insert_with(|| {
                anyhow::anyhow!(
                    "--attention-units must be >= 10000 (got {v}); smaller than one \
                     short chunk and the batcher would loop forever"
                )
            });
        } else {
            cfg.attention_units = Some(v);
        }
    }
    if let Some(v) = cli.max_tokens {
        // Flag-layer bounds only: the backend may still be Auto, so the REAL
        // per-model ceiling is `limits::resolve`'s job once a model is
        // chosen. Validating against the resolved backend here still turns
        // `--embedder f2llm --max-tokens 100000` into a usage error (exit 2)
        // instead of a model-open failure.
        let ceil = match cfg.backend {
            // The stub hashes text: no tokenizer, so no per-model ceiling.
            // `resolve` warns that the variable is inert there rather than
            // refusing a value it cannot judge.
            config::Backend::Stub => limits::CEILING_MAX,
            b => limits::ceiling_for(b.as_str()),
        };
        if v == 0 || v > ceil {
            flag_err.get_or_insert_with(|| {
                anyhow::anyhow!(
                    "--max-tokens must be 1..={ceil} for backend '{}' (got {v}) — the ceiling \
                     is that model's max_position_embeddings, and attention cost grows with \
                     the SQUARE of sequence length",
                    cfg.backend.as_str()
                )
            });
        } else {
            cfg.max_tokens = Some(v);
        }
    }
    if let Some(v) = cli.chunk_overlap_lines {
        if v > 20 {
            flag_err.get_or_insert_with(|| {
                anyhow::anyhow!("--chunk-overlap-lines must be 0..=20 (got {v})")
            });
        } else {
            // Not routed through Config::apply: the knob is chunker-local and
            // read straight from the environment (same pattern as EGR_QUIET).
            // A different overlap value produces different chunks; since 0.8.0
            // it rides in the ceremony digest, so the next `index` re-chunks
            // without --force.
            // SAFETY: single-threaded, before any embedder or walker thread.
            unsafe { std::env::set_var("EGR_CHUNK_OVERLAP_LINES", v.to_string()) };
        }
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

    // `--check-burn` is a whole-process MODE, not a command over a root: it
    // loads two runtimes in one process, which is the only way to compare them
    // on identical input. Handled before dispatch so no command can run with a
    // half-built index behind it.
    if let Some(mode) = cli.check_burn.as_deref() {
        // SAFETY: single-threaded, before any embedder exists; the daemon must
        // not serve one side of a numerics comparison.
        unsafe { std::env::set_var("EGR_NO_DAEMON", "1") };
        return egr_gpu::check_burn(mode, cli.json);
    }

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
            cmd_index(&root, &path, force, cli.json, no_ignore, dry_run)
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
            cmd_search(&cwd, &query, path.as_deref(), k, level, per_file, cli.json)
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
                cli.embedder.as_deref(),
                embedder_env_raw.as_deref(),
                cfg.backend,
                judge,
                judge_explicit,
                fast,
                cli.json,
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
                cli.json,
            )
        }
        Cmd::Status { fleet, check } => {
            if fleet {
                cmd_status_fleet(cli.json)
            } else {
                cmd_status(&cwd, cli.json, check)
            }
        }
        Cmd::Drop { path, all } => cmd_drop(&cwd, path.as_deref(), all, cli.json),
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
            cmd_verify(&cwd, &a.path_line, &a.quote, cli.json)
        }
        Cmd::Serve {
            detach,
            idle,
            stop,
            all,
            socket,
            no_warm,
        } => {
            // `serve` is the one command that is not about a root: skip root
            // canonicalization errors by not depending on them (already done
            // above, harmlessly). Its exit code is a value, not an error: a
            // second `serve` finding a live daemon is success.
            //
            // NOTE: no bare `?` here. `?` inside a match arm is `return
            // Err(..)` from main, which BYPASSES the `.inspect_err` chained
            // onto this match — the `--json` error envelope is constraint 10
            // ("every failure in --json mode is one JSON object on stdout")
            // and a serve bind failure that skipped it produced exit 1 with
            // EMPTY stdout, the exact worst failure shape the bounce tests
            // exist for. Handle the error inside the arm instead.
            let code = match daemon::run(
                daemon::ServeArgs {
                    detach: detach && !stop,
                    idle_s: idle,
                    stop,
                    stop_all: all,
                    socket: backend::socket_override(socket.as_deref()),
                    json: cli.json,
                    no_warm,
                },
                cli.quiet,
            ) {
                Ok(code) => code,
                Err(e) => {
                    if json_errors {
                        let full = format!("{e:#}");
                        let class_hint =
                            hint_from_chain(&e).unwrap_or_else(|| default_hint(&full));
                        let hint = if class_hint.starts_with("run with --help") {
                            full.rsplit_once(" — ")
                                .map(|(_, h)| h.to_string())
                                .unwrap_or(class_hint)
                        } else {
                            class_hint
                        };
                        println!(
                            "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                            json_str(&full),
                            json_str(&hint)
                        );
                    }
                    return Err(e);
                }
            };
            std::process::exit(code);
        }
    }
    .inspect_err(|e| {
        if json_errors {
            // `{:#}` renders the whole anyhow chain ("a: b: c"), which is
            // what a caller needs; `hint` is the actionable half when the
            // message follows our "… — run `egr index <path>`" convention.
            let full = format!("{e:#}");
            // Prefer the hint the failing TYPE carries (beside the refusal it
            // belongs to), then the class map, then the message's own "— do X"
            // tail. The class map produces consistent wording across commands.
            let class_hint = hint_from_chain(e).unwrap_or_else(|| default_hint(&full));
            let hint = if class_hint.starts_with("run with --help") {
                full.rsplit_once(" — ")
                    .map(|(_, h)| h.to_string())
                    .unwrap_or(class_hint)
            } else {
                class_hint
            };
            println!(
                "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
                json_str(&full),
                json_str(&hint)
            );
        }
    })
}

/// A `--json` run must never end with an empty stdout and exit 101 (constraint 10).
///
/// BACKSTOP only. The real fixes are the named refusals; this catches the shapes
/// they cannot cover — chiefly cubecl's device init, which does `.expect(..)` on
/// its own client thread, so the panic never crosses this thread's
/// `catch_unwind` (T4 §2.1, measured 2026-11-24: exit 101, 0 bytes on stdout).
///
/// The envelope is printed from the hook, then the process exits 1 in it. A
/// panic message is not a `{:#}` anyhow chain, so it is also printed to stderr
/// (the JSON stream is the contract; the backtrace stays where a human looks).
fn install_json_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // Keep the default rendering (file:line, payload, backtrace hint) so
        // nothing a developer relies on is lost.
        prev(info);
        let msg = match info.payload().downcast_ref::<&str>() {
            Some(s) => (*s).to_string(),
            None => match info.payload().downcast_ref::<String>() {
                Some(s) => s.clone(),
                None => "panic (non-string payload)".to_string(),
            },
        };
        // The panicking thread, by name where it has one: cubecl's `expect`
        // runs on `egr-embed`-style workers, and knowing that is what separates
        // "our bug" from "the backend's init refused".
        let thread = std::thread::current().name().unwrap_or("<unnamed>").to_string();
        let envelope = format!(
            "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
            json_str(&format!(
                "internal panic on thread `{thread}`: {msg} — this is a bug, not a \
                 usage error; the JSON contract still holds so a caller is not left \
                 guessing"
            )),
            json_str("re-run with the same arguments; if it repeats, this is an egr bug — \
                      `RUST_BACKTRACE=1` and the stderr trace will place it")
        );
        println!("{envelope}");
        // Flush before exiting: `std::process::exit` does not run destructors,
        // and an unflushed line buffer is exactly the empty stdout this exists
        // to prevent.
        use std::io::Write;
        let _ = std::io::stdout().flush();
        std::process::exit(1);
    }));
}

// `cli` stays here: it is the argv surface, and nothing below this crate
// parses argv.
mod cli;
