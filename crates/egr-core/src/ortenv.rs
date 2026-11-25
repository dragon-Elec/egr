//! ONE process-wide ONNX Runtime environment, shared by every backend that
//! can be alive in the same process.
//!
//! Why this module exists: `ort::init().build()` succeeds at most ONCE per
//! process — ort keeps a process-global `CURRENT_ENV` OnceLock that is never
//! reset, and a second `build()` errors `only one environment is allowed per
//! process` even after the first `Environment` is dropped (verified in
//! ort 2.0.0-rc.15 source: `CURRENT_ENV.get().is_some()` short-circuits
//! before the Weak is ever probed). Every backend used to build its own
//! env, which was fine while one process built at most ONE backend. `egr
//! quick` broke that assumption: it holds the potion static filter AND the
//! f2llm rerank backend in the same process. The second load failed — and
//! would have shipped as "quick works only with --fast" if the rerank path
//! weren't integration-tested.
//!
//! A leaked-`Box`leak Environment is correct here on every axis:
//! - sessions keep working after the builder drops (the C env outlives);
//! - the process exits right after the command — the "leak" lives seconds;
//! - `build()` is idempotent: concurrent/late callers get the same pointer.
//!
//! Backends that still build their own env (none after this change: f2llm,
//! gemma and potion all route here) would fail; the single constructor in
//! this module is the one place the rule can be enforced.

use ort::environment::Environment;

/// The shared environment. Leaked on purpose — see module docs.
pub(crate) fn shared() -> &'static Environment {
    static ENV: std::sync::OnceLock<Environment> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .build()
            .expect("ort environment init failed (first and only per-process init)")
    })
}
