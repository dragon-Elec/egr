//! Config file (tier 2 of SPEC §5's three-tier control model).
//!
//! Tier 1 = MCP tool schema (coarse verbs, no knobs). Tier 2 = this file
//! (user-owned nouns: which model, how much RAM, how fusion weights). Tier 3 =
//! CLI flags (session-scoped overrides, never persisted).
//!
//! Precedence, highest first:
//!   1. CLI flag          `--embedder gemma`
//!   2. environment       `EGR_EMBEDDER=gemma`   (kept for the probe harness)
//!   3. project config    `<root>/.egr.toml`
//!   4. user config       `$XDG_CONFIG_HOME/egr/config.toml` (~/.config/egr/config.toml)
//!   5. built-in defaults (auto-detect the backend, 1.0 fusion weights, …)
//!
//! Why a file at all: after two real backends existed, `profile = "speed"` is
//! a noun a user can own, while `EGR_EMBEDDER=f2llm` is a shell incantation
//! that has to be retyped. The file is deliberately *small* — every key here
//! is something that changes results or resource use, never a debug switch
//! (those stay in tier 3, where they cannot be persisted by accident).
//!
//! Nothing in this module is required: a missing file, a missing key, or an
//! unknown key all resolve to defaults with a warning on stderr. An unknown
//! *value* for a known key is an error — silently ignoring `profile = "fast"`
//! would mean the user runs a backend they did not ask for.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use crate::infer::RuntimeKind;

/// Which embedding backend to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// Pick the best available: f2llm, else gemma, else stub.
    Auto,
    /// Deterministic hash vectors — no model, no semantics (tests/control arm).
    Stub,
    /// EmbeddingGemma-2 q8: best recall, 24 layers, heavy.
    Gemma,
    /// F2LLM-80M q8: ~4x faster and 4x smaller, one recall point behind.
    F2llm,
}

impl Backend {
    pub fn as_str(self) -> &'static str {
        match self {
            Backend::Auto => "auto",
            Backend::Stub => "stub",
            Backend::Gemma => "gemma",
            Backend::F2llm => "f2llm",
        }
    }

    /// Public parser for CLI/flag callers. `None` on unknown input rather than
    /// silently defaulting — a typo must not choose a backend.
    pub fn parse_public(s: &str) -> Option<Self> {
        Self::parse(s)
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Backend::Auto),
            "stub" => Some(Backend::Stub),
            "gemma" => Some(Backend::Gemma),
            "f2llm" => Some(Backend::F2llm),
            _ => None,
        }
    }
}

/// Document ceremony mode for the embedded text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocTitle {
    /// No prefix; embed the chunk body alone.
    None,
    /// `title: <filename> | text: <body>`.
    File,
    /// `title: <dir>/<filename> | text: <body>`.
    Parent,
}

impl DocTitle {
    fn as_env(self) -> &'static str {
        match self {
            // The backend's raw mode is the empty string; see f2llm.rs.
            DocTitle::None => "",
            DocTitle::File => "file",
            DocTitle::Parent => "parent",
        }
    }

    /// Public parser for CLI/flag callers. `None` on unknown input.
    pub fn parse_public(s: &str) -> Option<Self> {
        Self::parse(s)
    }

    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "raw" | "off" | "" => Some(DocTitle::None),
            "file" => Some(DocTitle::File),
            "parent" => Some(DocTitle::Parent),
            _ => None,
        }
    }
}

/// The effective config after merging every layer. Built once at startup.
#[derive(Debug, Clone)]
pub struct Config {
    pub backend: Backend,
    /// Inference runtime (`ort` | `burn`), defaulting to ort. Kept out of
    /// `backend` on purpose: model choice and engine choice are independent
    /// axes (SPEC §5.4), and folding them would make "f2llm on burn" and
    /// "gemma on ort" need separate enum arms.
    pub infer_runtime: Option<RuntimeKind>,
    pub threads: Option<usize>,
    pub attention_units: Option<usize>,
    pub chunk_max_chars: Option<usize>,
    /// Per-text token cap (`EGR_MAX_TOKENS`, SPEC §9.8). This is the only
    /// knob the file tier carries for the token budget; `--allow-truncation`
    /// is deliberately absent from the file, because an escape hatch must
    /// not be persistable by accident (see `limits.rs`).
    pub max_tokens: Option<usize>,
    pub doc_title: Option<DocTitle>,
    pub vector_weight: Option<f32>,
    pub lexical_weight: Option<f32>,
    pub query_task: Option<String>,
    /// Where this config came from, for `status`/telemetry honesty.
    pub sources: Vec<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        // Built-in defaults ARE the design: auto backend (hardware-aware),
        // model-chosen thread/budget, 1.0/1.0 fusion. Nothing here should
        // need overriding for normal use — that is the whole point of §5's
        // "don't expose the knob" rule.
        Self {
            backend: Backend::Auto,
            infer_runtime: None,
            threads: None,
            attention_units: None,
            chunk_max_chars: None,
            max_tokens: None,
            doc_title: None,
            vector_weight: None,
            lexical_weight: None,
            query_task: None,
            sources: Vec::new(),
        }
    }
}
impl Config {
    /// Load and merge: project file, then user file (project wins), then
    /// environment. CLI flags are applied later by `main` because they must
    /// win over everything.
    pub fn load(root: &Path) -> Result<Self> {
        let mut cfg = Config::default();

        // Lowest precedence among files: user config.
        if let Some(p) = user_config_path() {
            if p.is_file() {
                cfg.merge_file(&p)?;
                cfg.sources.push(p);
            }
        }
        // Project config wins over user config (more specific).
        let project = root.join(".egr.toml");
        if project.is_file() {
            cfg.merge_file(&project)?;
            cfg.sources.push(project);
        }
        // Environment is above files but below flags (flags are applied by main).
        cfg.merge_env();
        Ok(cfg)
    }

    fn merge_file(&mut self, path: &Path) -> Result<()> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read config {}", path.display()))?;
        let table: toml::Table = raw
            .parse()
            .with_context(|| format!("parse {} (expected TOML)", path.display()))?;

        let ctx = |k: &str| format!("{}: key `{k}`", path.display());

        for (key, val) in &table {
            match key.as_str() {
                "profile" => {
                    let v = val.as_str().with_context(|| ctx("profile"))?;
                    // Profiles are the user-facing nouns; they expand to the
                    // concrete knobs below. "speed" is the default model
                    // (f2llm), "quality" is gemma.
                    self.backend = match v.trim().to_ascii_lowercase().as_str() {
                        "speed" | "fast" | "tiny" => Backend::F2llm,
                        "quality" | "best" | "accurate" => Backend::Gemma,
                        "stub" | "test" => Backend::Stub,
                        other => anyhow::bail!(
                            "{}: profile must be speed|quality|stub (got '{other}')",
                            path.display()
                        ),
                    };
                }
                "backend" | "embedder" => {
                    let v = val.as_str().with_context(|| ctx(key))?;
                    self.backend = Backend::parse(v).with_context(|| {
                        format!(
                            "{}: backend must be auto|stub|gemma|f2llm (got '{v}')",
                            path.display()
                        )
                    })?;
                }
                "threads" => {
                    let n = val
                        .as_integer()
                        .with_context(|| ctx("threads"))?
                        .clamp(1, 32) as usize;
                    self.threads = Some(n);
                }
                "attention_units" => {
                    let n = val
                        .as_integer()
                        .with_context(|| ctx("attention_units"))?
                        .max(10_000) as usize;
                    self.attention_units = Some(n);
                }
                "chunk_max_chars" => {
                    let n = val
                        .as_integer()
                        .with_context(|| ctx("chunk_max_chars"))?
                        .clamp(500, 20_000) as usize;
                    self.chunk_max_chars = Some(n);
                }
                "max_tokens" => {
                    // The per-MODEL ceiling is not known here (the backend may
                    // still be Auto), so this clamps to the largest shipped
                    // ceiling and leaves the real per-model check to
                    // `limits::resolve`, which refuses with the arithmetic.
                    let n = val
                        .as_integer()
                        .with_context(|| ctx("max_tokens"))?
                        .clamp(1, crate::limits::CEILING_MAX as i64)
                        as usize;
                    self.max_tokens = Some(n);
                }
                "doc_title" => {
                    let v = val.as_str().with_context(|| ctx("doc_title"))?;
                    self.doc_title = Some(DocTitle::parse(v).with_context(|| {
                        format!(
                            "{}: doc_title must be none|file|parent (got '{v}')",
                            path.display()
                        )
                    })?);
                }
                "vector_weight" => {
                    let f = val
                        .as_float()
                        .or_else(|| val.as_integer().map(|i| i as f64))
                        .with_context(|| ctx("vector_weight"))?;
                    self.vector_weight = Some((f as f32).clamp(0.0, 4.0));
                }
                "lexical_weight" => {
                    let f = val
                        .as_float()
                        .or_else(|| val.as_integer().map(|i| i as f64))
                        .with_context(|| ctx("lexical_weight"))?;
                    self.lexical_weight = Some((f as f32).clamp(0.0, 4.0));
                }
                "query_task" => {
                    let v = val.as_str().with_context(|| ctx("query_task"))?;
                    self.query_task = Some(v.to_string());
                }
                "infer_runtime" => {
                    let v = val.as_str().with_context(|| ctx("infer_runtime"))?;
                    self.infer_runtime = Some(RuntimeKind::parse_public(v).with_context(|| {
                        format!(
                            "{}: infer_runtime must be ort|burn (got '{v}')",
                            path.display()
                        )
                    })?);
                }
                // Unknown keys are a warning, not an error: a config written
                // for a newer egr must not brick an older binary. But it must
                // be VISIBLE — a silently ignored key is a silent lie.
                other => {
                    eprintln!(
                        "warning: {}: unknown key `{other}` ignored (typo?)",
                        path.display()
                    );
                }
            }
        }
        Ok(())
    }

    /// Environment sits between files and flags, because the probe harness
    /// depends on it and rewriting the harness is not worth it.
    fn merge_env(&mut self) {
        if let Ok(v) = std::env::var("EGR_EMBEDDER") {
            if let Some(b) = Backend::parse(&v) {
                self.backend = b;
            }
        }
        if let Ok(v) = std::env::var("EGR_INFER_RUNTIME") {
            // A junk value is NOT discarded here: leaving it in place means
            // `RuntimeKind::resolved` refuses it at load with the valid set,
            // instead of this tier silently repairing it to the default.
            if let Some(k) = RuntimeKind::parse_public(&v) {
                self.infer_runtime = Some(k);
            }
        }
        if let Some(v) = env_usize("EGR_THREADS") {
            self.threads = Some(v.clamp(1, 32));
        }
        if let Some(v) = env_usize("EGR_ATTENTION_UNITS") {
            self.attention_units = Some(v.max(10_000));
        }
        if let Some(v) = env_usize("EGR_CHUNK_MAX_CHARS") {
            self.chunk_max_chars = Some(v.clamp(500, 20_000));
        }
        if std::env::var_os(crate::limits::ENV_TOKEN_LIMIT).is_some() {
            // Just "the env tier outranks the file tier": `max_tokens` stays
            // None so `apply` will not overwrite the variable, and
            // `limits::resolve` — the one owner of this knob's validation —
            // is what sees the value. Clamping here would silently repair a
            // junk or over-ceiling value that `resolve` is supposed to
            // refuse, with the arithmetic, at model open.
            self.max_tokens = None;
        }
        if let Ok(v) = std::env::var("EGR_DOC_TITLE") {
            if let Some(d) = DocTitle::parse(&v) {
                self.doc_title = Some(d);
            }
        }
        if let Ok(v) = std::env::var("EGR_VECTOR_WEIGHT") {
            if let Ok(f) = v.parse::<f32>() {
                self.vector_weight = Some(f.clamp(0.0, 4.0));
            }
        }
        if let Ok(v) = std::env::var("EGR_LEXICAL_WEIGHT") {
            if let Ok(f) = v.parse::<f32>() {
                self.lexical_weight = Some(f.clamp(0.0, 4.0));
            }
        }
        if let Ok(v) = std::env::var("EGR_QUERY_TASK") {
            self.query_task = Some(v);
        }
    }

    /// Push the resolved config into the process environment, which is how the
    /// backend modules receive their settings (they read env, they do not take
    /// a config dependency — that keeps the embedder modules testable and the
    /// config layer free of backend knowledge).
    ///
    /// # Safety
    /// Must be called while the process is single-threaded, before any embedder
    /// or walker thread exists.
    pub unsafe fn apply(&self) {
        unsafe {
            // `Auto` must NOT be written: it is the absence of an override, and
            // the embedder's env parser only accepts the three concrete names.
            // Writing "auto" made every unconfigured run fail with
            // "EGR_EMBEDDER must be 'stub', 'gemma' or 'f2llm', got 'auto'".
            if self.backend != Backend::Auto {
                std::env::set_var("EGR_EMBEDDER", self.backend.as_str());
            }
            if let Some(v) = self.threads {
                std::env::set_var("EGR_THREADS", v.to_string());
            }
            if let Some(v) = self.attention_units {
                std::env::set_var("EGR_ATTENTION_UNITS", v.to_string());
            }
            if let Some(v) = self.chunk_max_chars {
                std::env::set_var("EGR_CHUNK_MAX_CHARS", v.to_string());
            }
            if let Some(v) = self.max_tokens {
                std::env::set_var(crate::limits::ENV_TOKEN_LIMIT, v.to_string());
            }
            if let Some(k) = self.infer_runtime {
                // Set the resolved value so `infer::RuntimeKind::resolved` (the
                // ONE reader used by the embedder, the daemon and the status
                // line) sees one answer whatever tier produced it.
                std::env::set_var("EGR_INFER_RUNTIME", k.as_str());
            }
            if let Some(v) = self.doc_title {
                std::env::set_var("EGR_DOC_TITLE", v.as_env());
            }
            if let Some(v) = self.vector_weight {
                std::env::set_var("EGR_VECTOR_WEIGHT", v.to_string());
            }
            if let Some(v) = self.lexical_weight {
                std::env::set_var("EGR_LEXICAL_WEIGHT", v.to_string());
            }
            if let Some(v) = &self.query_task {
                std::env::set_var("EGR_QUERY_TASK", v);
            }
        }
    }
}

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok()?.trim().parse().ok()
}

/// `$XDG_CONFIG_HOME/egr/config.toml`, else `~/.config/egr/config.toml`.
fn user_config_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(base.join("egr").join("config.toml"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_parse_is_case_insensitive_and_rejects_junk() {
        assert_eq!(Backend::parse("F2LLM"), Some(Backend::F2llm));
        assert_eq!(Backend::parse(" Gemma "), Some(Backend::Gemma));
        assert_eq!(Backend::parse("auto"), Some(Backend::Auto));
        assert_eq!(Backend::parse("fast"), None, "profiles are not backends");
        assert_eq!(Backend::parse(""), None);
    }

    #[test]
    fn doc_title_none_maps_to_empty_string_for_the_backend() {
        // The backend's raw mode is "" — `none` must not silently become the
        // default "file" (that was a real bug caught by writing this spec).
        assert_eq!(DocTitle::parse("none"), Some(DocTitle::None));
        assert_eq!(DocTitle::None.as_env(), "");
        assert_eq!(DocTitle::File.as_env(), "file");
        assert_eq!(DocTitle::Parent.as_env(), "parent");
        assert_eq!(DocTitle::parse("bogus"), None);
    }

    #[test]
    fn defaults_expose_no_knobs() {
        // §5 rule: normal use needs zero configuration.
        let c = Config::default();
        assert_eq!(c.backend, Backend::Auto);
        assert!(c.threads.is_none());
        assert!(c.attention_units.is_none());
        assert!(c.chunk_max_chars.is_none());
        assert!(c.max_tokens.is_none());
        assert!(c.doc_title.is_none());
        assert!(c.vector_weight.is_none());
        assert!(c.lexical_weight.is_none());
        assert!(c.query_task.is_none());
        assert!(c.sources.is_empty());
    }

    #[test]
    fn profile_expands_to_backend_and_unknown_value_errors() {
        let dir = std::env::temp_dir().join(format!("egr-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(".egr.toml");

        std::fs::write(&p, "profile = \"speed\"\n").unwrap();
        let mut c = Config::default();
        c.merge_file(&p).unwrap();
        assert_eq!(c.backend, Backend::F2llm);

        std::fs::write(&p, "profile = \"quality\"\n").unwrap();
        let mut c = Config::default();
        c.merge_file(&p).unwrap();
        assert_eq!(c.backend, Backend::Gemma);

        // Unknown *value* must error: silently defaulting would run a backend
        // the user did not ask for.
        std::fs::write(&p, "profile = \"ultra\"\n").unwrap();
        let mut c = Config::default();
        assert!(c.merge_file(&p).is_err());

        // Unknown *key* is a warning, not an error (forward compatibility).
        std::fs::write(&p, "future_knob = 3\n").unwrap();
        let mut c = Config::default();
        assert!(c.merge_file(&p).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn weights_and_sizes_clamp_without_error() {
        let dir = std::env::temp_dir().join(format!("egr-cfg2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(".egr.toml");
        std::fs::write(
            &p,
            "vector_weight = 9.0\nlexical_weight = -2\nthreads = 99\nchunk_max_chars = 10\n",
        )
        .unwrap();
        let mut c = Config::default();
        c.merge_file(&p).unwrap();
        assert_eq!(c.vector_weight, Some(4.0), "clamped high");
        assert_eq!(c.lexical_weight, Some(0.0), "clamped low");
        assert_eq!(c.threads, Some(32), "threads clamped to 32");
        assert_eq!(c.chunk_max_chars, Some(500), "chunk cap clamped low");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
