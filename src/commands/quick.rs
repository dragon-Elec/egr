//! `egr quick <query> <path>`: one-shot retrieval over a never-indexed tree.
//!
//! Thin command layer: validates argv (k clamp, budget > 0, detail parsing
//! — same rules and warning text as `search`), runs the pipeline, renders.
//! All substance lives in `crate::quick`.

use anyhow::{Context, Result};
use std::path::Path;

use crate::commands::Detail;
use crate::quick::{self, QuickOptions};

/// Validate and normalize the four `quick` ranking knobs, applying the
/// flag > env > default precedence. Returns the resolved `QuickOptions`
/// inputs or a usage-class error (the caller maps it to exit 2).
///
/// These are candidate-selection / input-shape knobs, NOT ceremony: they do
/// not enter `ceremony::document_digest` (see `quick::slice_words` for why
/// `--rerank-slice-words` is exempt from the digest even though it changes
/// the text reaching the embedder — `quick` persists nothing).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_knobs(
    rerank_slice_words: Option<i64>,
    union_cap: Option<usize>,
    static_depth: Option<String>,
    bm25_quota: Option<String>,
) -> Result<(usize, quick::route::Overrides)> {
    // --rerank-slice-words: 0 is legal (whole chunk); negative is malformed.
    // Typed i64 so an explicit negative produces OUR message + hint rather
    // than clap's generic "invalid value" (still exit 2, but actionable).
    let slice_raw: i64 = match rerank_slice_words {
        Some(n) => n,
        None => match std::env::var("EGR_RERANK_SLICE_WORDS") {
            Ok(v) => v.trim().parse::<i64>().map_err(|_| {
                anyhow::anyhow!(
                    "EGR_RERANK_SLICE_WORDS must be a non-negative integer (got '{v}'); \
                     0 means use the whole chunk"
                )
            })?,
            Err(_) => quick::SLICE_WORDS as i64,
        },
    };
    if slice_raw < 0 {
        // A negative slice is nonsense: it can neither slice nor mean "all".
        anyhow::bail!(
            "--rerank-slice-words must be >= 0 (got {slice_raw}); 0 means use the whole \
             chunk (no slicing), a positive value keeps the first N words"
        );
    }
    let slice = slice_raw as usize;

    // --union-cap: 1..=200. Out of range is malformed, with the reason.
    let union =
        match union_cap {
            Some(n) => Some(n),
            None => match std::env::var("EGR_UNION_CAP") {
                Ok(v) => Some(v.trim().parse::<usize>().map_err(|_| {
                    anyhow::anyhow!("EGR_UNION_CAP must be an integer (got '{v}')")
                })?),
                Err(_) => None,
            },
        };
    if let Some(n) = union {
        if !(1..=200).contains(&n) {
            anyhow::bail!(
                "--union-cap must be 1..=200 (got {n}); below 1 the candidate set is empty \
                 (nothing can be reranked), above 200 the union grows without the rerank's \
                 28-slot design budget"
            );
        }
    }

    // --static-depth: `auto` (or absent) routes by query shape; an explicit N
    // overrides for BOTH shapes. 0 is malformed (a depth of 0 feeds no static
    // candidates).
    let depth = parse_auto_usize("--static-depth", static_depth, "EGR_STATIC_DEPTH", false)?;
    // --bm25-quota: same `auto` contract, but 0 is LEGAL here — it is the
    // natural-language default and means "disable the transient FTS leg".
    let quota = parse_auto_usize("--bm25-quota", bm25_quota, "EGR_BM25_QUOTA", true)?;

    Ok((
        slice,
        quick::route::Overrides {
            static_depth: depth,
            bm25_quota: quota,
            union_cap: union,
        },
    ))
}

/// Parse a `N|auto` knob: `None` for `auto`/absent, `Some(n)` for an explicit
/// value. Rejects junk and negatives. `allow_zero` decides whether an explicit
/// `0` is a legal value (`--bm25-quota 0` disables the leg) or a malformed ask
/// (`--static-depth 0` feeds no candidates).
fn parse_auto_usize(
    flag: &str,
    flag_val: Option<String>,
    env_key: &str,
    allow_zero: bool,
) -> Result<Option<usize>> {
    let raw = match flag_val {
        Some(v) => v,
        None => match std::env::var(env_key) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        },
    };
    let t = raw.trim();
    if t.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let n = t
        .parse::<usize>()
        .map_err(|_| anyhow::anyhow!("{flag} must be an integer or `auto` (got '{t}')"))?;
    if n == 0 && !allow_zero {
        anyhow::bail!(
            "{flag} must be >= 1 or `auto` (got 0); `auto` selects the query-shape default"
        );
    }
    Ok(Some(n))
}

pub(crate) fn cmd_quick(
    query: &str,
    target: &Path,
    k_in: usize,
    detail: Detail,
    per_file: usize,
    fast: bool,
    budget_s: f64,
    max_bytes: u64,
    no_ignore: bool,
    // Already resolved by `resolve_knobs` at dispatch (so a bad value is a
    // usage-class exit 2, not a command failure).
    rerank_slice_words: usize,
    overrides: quick::route::Overrides,
    judge: crate::judge::Choice,
    judge_explicit: bool,
    locator: crate::quick::LocatorMode,
    json: bool,
) -> Result<()> {
    let k = k_in.clamp(1, 100);
    if k != k_in {
        eprintln!("warning: k clamped {k_in} -> {k}");
    }
    if budget_s <= 0.0 {
        // clap validates this too; kept here for non-argv callers (tests).
        anyhow::bail!("--budget must be > 0 (got {budget_s})");
    }
    if max_bytes == 0 {
        anyhow::bail!("--max-bytes must be > 0 (got 0)");
    }
    if !target.exists() {
        anyhow::bail!(
            "path not accessible: {} — check the path exists and is readable",
            target.display()
        );
    }
    let opts = QuickOptions {
        query,
        target,
        k,
        per_file,
        fast,
        budget_s,
        max_bytes,
        no_ignore,
        rerank_slice_words,
        overrides,
        judge,
        judge_explicit,
        locator,
    };
    let out = quick::run(&opts).with_context(|| "quick failed")?;
    if json {
        println!("{}", quick::render::render_json(&out, query, k, detail));
    } else {
        if out.results.is_empty() {
            println!("no results");
        } else {
            quick::render::render_human(&out, query, detail);
        }
        // Human telemetry on stderr — same rule as `search`: stdout stays
        // the result list; silent under --quiet; inside the JSON object in
        // --json mode (which returned above).
        if !super::quiet() {
            eprintln!(
                "timings: walk={} static={} fts={} rerank={} judge_load={} embedder_load={} \
                 daemon={} via_daemon={} total={} mode={} judge={} est_seconds={:.1}s",
                out.timings.walk,
                out.timings.static_ms,
                out.timings.fts,
                out.timings.rerank,
                out.timings.judge_load,
                out.timings.embedder_load,
                out.timings.daemon,
                out.timings.via_daemon,
                out.timings.total,
                out.mode,
                out.judge.as_deref().unwrap_or("-"),
                out.est_seconds
            );
            // Skips are named, not counted silently (§2.5) — human mode only;
            // --json carries the same numbers inside the object.
            for (n, label) in [
                (out.stats.binary, "binary"),
                (out.stats.too_big, ">32MB"),
                (out.stats.non_utf8, "non-utf8"),
                (out.stats.failed, "failed"),
            ] {
                if n > 0 {
                    eprintln!("warning: {n} files skipped ({label})");
                }
            }
        }
    }
    Ok(())
}

/// Resolve `--judge`: flag > `EGR_JUDGE` > [`judge::Choice::DEFAULT`].
///
/// Separate from [`resolve_knobs`] because it is not a ranking *shape* knob:
/// it selects WHICH model judges, and a bad value must be a usage error naming
/// both arms (exit 2), never a silent fallback to the other judge. `None` from
/// the parser means "not a judge"; the caller decides the exit class.
/// Returns the choice and whether it was EXPLICIT (flag or env present).
/// Validate `--locator` / `EGR_LOCATOR`.
///
/// Three values, each with a distinct measured meaning (see `LocatorMode`):
/// `off` (default), `pick`, `maxsim-rrf`. Junk is a usage-class error (exit 2)
/// with the accepted list, rather than a silent fallback to `off` — a knob
/// that quietly ignores a typo is a knob that lies about what ran.
pub(crate) fn resolve_locator(flag: Option<&str>) -> Result<crate::quick::LocatorMode> {
    let raw = match flag {
        Some(v) => v.to_string(),
        None => match std::env::var("EGR_LOCATOR") {
            Ok(v) => v,
            Err(_) => return Ok(crate::quick::LocatorMode::default()),
        },
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "off" => Ok(crate::quick::LocatorMode::Off),
        "pick" => Ok(crate::quick::LocatorMode::Pick),
        "maxsim-rrf" => Ok(crate::quick::LocatorMode::MaxSimRrf),
        other => anyhow::bail!(
            "--locator must be one of: off (default), pick, maxsim-rrf (got '{other}')"
        ),
    }
}

pub(crate) fn resolve_judge(flag: Option<&str>) -> Result<(crate::judge::Choice, bool)> {
    if let Some(v) = flag {
        let c = crate::judge::Choice::parse(v)
            .ok_or_else(|| anyhow::anyhow!("--judge must be hs1 or embedder (got '{v}')"))?;
        return Ok((c, true));
    }
    let explicit = std::env::var_os("EGR_JUDGE").is_some();
    Ok((crate::judge::Choice::from_env()?, explicit))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default path: no flags, no env → slice 110, all overrides `None`.
    /// This is the `--rerank-slice-words` half of the default-identity pin
    /// (the router half lives in `quick::tests`).
    #[test]
    fn no_flags_resolve_to_the_default_slice() {
        let _env = crate::testlock::env();
        for k in [
            "EGR_RERANK_SLICE_WORDS",
            "EGR_UNION_CAP",
            "EGR_STATIC_DEPTH",
            "EGR_BM25_QUOTA",
        ] {
            unsafe { std::env::remove_var(k) };
        }
        let (slice, ov) = resolve_knobs(None, None, None, None).unwrap();
        assert_eq!(slice, quick::SLICE_WORDS, "default slice must be 110");
        assert!(ov.static_depth.is_none());
        assert!(ov.bm25_quota.is_none());
        assert!(ov.union_cap.is_none());
    }

    #[test]
    fn slice_words_accepts_zero_and_rejects_negative() {
        // 0 is legal: whole chunk.
        let (slice, _) = resolve_knobs(Some(0), None, None, None).unwrap();
        assert_eq!(slice, 0);
        // Explicit 110 == default.
        let (slice, _) = resolve_knobs(Some(110), None, None, None).unwrap();
        assert_eq!(slice, quick::SLICE_WORDS);
        // Negative is a clear usage error with a hint about 0.
        let err = resolve_knobs(Some(-1), None, None, None).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("--rerank-slice-words must be >= 0"), "{msg}");
        assert!(msg.contains("whole chunk"), "hint must explain 0: {msg}");
    }

    #[test]
    fn union_cap_range_is_enforced_with_a_reason() {
        assert_eq!(
            resolve_knobs(None, Some(1), None, None)
                .unwrap()
                .1
                .union_cap,
            Some(1)
        );
        assert_eq!(
            resolve_knobs(None, Some(200), None, None)
                .unwrap()
                .1
                .union_cap,
            Some(200)
        );
        for bad in [0usize, 201, 1000] {
            let err = resolve_knobs(None, Some(bad), None, None).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains("--union-cap must be 1..=200"),
                "bad {bad}: {msg}"
            );
            assert!(msg.contains("(got"), "must name the value: {msg}");
        }
    }

    #[test]
    fn auto_and_explicit_values_parse_for_both_auto_knobs() {
        // `auto` → None (shape default); absent → None.
        let (_, ov) = resolve_knobs(None, None, Some("auto".into()), Some("auto".into())).unwrap();
        assert!(ov.static_depth.is_none());
        assert!(ov.bm25_quota.is_none());
        // Explicit values override for both shapes.
        let (_, ov) = resolve_knobs(None, None, Some("40".into()), Some("7".into())).unwrap();
        assert_eq!(ov.static_depth, Some(40));
        assert_eq!(ov.bm25_quota, Some(7));
        // bm25-quota 0 is LEGAL (disables the FTS leg) — the NL default.
        let (_, ov) = resolve_knobs(None, None, None, Some("0".into())).unwrap();
        assert_eq!(ov.bm25_quota, Some(0));
        // static-depth 0 is malformed (feeds no candidates).
        let err = resolve_knobs(None, None, Some("0".into()), None).unwrap_err();
        assert!(
            format!("{err:#}").contains("--static-depth must be >= 1 or `auto`"),
            "{err:#}"
        );
        // Junk for either.
        assert!(resolve_knobs(None, None, Some("lots".into()), None).is_err());
        assert!(resolve_knobs(None, None, None, Some("half".into())).is_err());
    }

    /// Flag wins over env; env wins over default. Uses the env lock because
    /// `resolve_knobs` reads process-global variables.
    #[test]
    fn flag_overrides_env_overrides_default() {
        let _env = crate::testlock::env();
        for k in [
            "EGR_RERANK_SLICE_WORDS",
            "EGR_UNION_CAP",
            "EGR_STATIC_DEPTH",
            "EGR_BM25_QUOTA",
        ] {
            unsafe { std::env::remove_var(k) };
        }
        // SAFETY: env lock held.
        unsafe { std::env::set_var("EGR_RERANK_SLICE_WORDS", "50") };
        unsafe { std::env::set_var("EGR_UNION_CAP", "40") };
        unsafe { std::env::set_var("EGR_STATIC_DEPTH", "9") };
        unsafe { std::env::set_var("EGR_BM25_QUOTA", "3") };
        // env alone.
        let (slice, ov) = resolve_knobs(None, None, None, None).unwrap();
        assert_eq!(slice, 50);
        assert_eq!(ov.union_cap, Some(40));
        assert_eq!(ov.static_depth, Some(9));
        assert_eq!(ov.bm25_quota, Some(3));
        // flag wins over env.
        let (slice, ov) =
            resolve_knobs(Some(7), Some(60), Some("11".into()), Some("0".into())).unwrap();
        assert_eq!(slice, 7);
        assert_eq!(ov.union_cap, Some(60));
        assert_eq!(ov.static_depth, Some(11));
        assert_eq!(ov.bm25_quota, Some(0));
        for k in [
            "EGR_RERANK_SLICE_WORDS",
            "EGR_UNION_CAP",
            "EGR_STATIC_DEPTH",
            "EGR_BM25_QUOTA",
        ] {
            unsafe { std::env::remove_var(k) };
        }
    }
}
