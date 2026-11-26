//! Where model artifacts live, resolved at RUN time for every caller.
//!
//! An installed binary is not compiled beside `models/`: `egr` and `egr-gpu` are
//! copied into `target/<profile>/` (or `/usr/bin`), so `current_exe()` has no
//! `models/` above it and the compile-time `EGR_REPO_ROOT` names whichever
//! worktree compiled last — every checkout shares one `CARGO_TARGET_DIR`
//! (`.cargo/config.toml`, deliberate) and build-script output is cached per
//! package. Measured 2026-11-26: the iterate binary resolved model artifacts
//! under `/tmp/opencode/egr-base`, a worktree that no longer existed, so `quick`
//! refused with `potion artifact missing` on a box that had the weights staged.
//!
//! Resolution order, mirroring `pyegr/models_root.py`:
//!
//! 1. `EGR_MODELS_DIR` — explicit. Set but not a directory is a REFUSAL, never a
//!    fall-through: a different directory hashes different weights, and the
//!    model identity the swap gate compares would change silently.
//! 2. The checkout — `<repo_root>/models` when it exists. `repo_root()` keeps
//!    `EGR_REPO_ROOT` first, so a lane or test that pins one is unchanged.
//! 3. `$XDG_DATA_HOME/egr/models`, else `~/.local/share/egr/models` — the
//!    per-user location an installed binary can populate.
//! 4. A named refusal listing every path tried and naming `EGR_MODELS_DIR`.
//!
//! One refinement on the Python order, and it is what an installed binary
//! needs: the walk is **per model**, not per root. A checkout whose `models/`
//! holds f2llm and hs1 but never staged `potion/` must not shadow a complete
//! per-user install — "staged" means this model's own required files are there
//! (`ModelSpec::staged_in`), not that a directory of the right name exists.
//! A model present in both is still taken from the checkout, so weights do not
//! move between runs; `EGR_MODELS_DIR` remains the only HARD pin.
//!
//! Per-model overrides (`EGR_F2LLM_DIR`, `EGR_HS1_DIR`, `EGR_POTION_DIR`) still
//! win for their own artifact in [`ModelSpec::dir`], because they were the
//! documented escape hatch before a shared root existed.
//!
//! [`ModelSpec::dir`]: crate::models::registry::ModelSpec::dir

use anyhow::Result;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// The one knob for the whole tree. Per-model overrides are named in
/// [`crate::models::registry::ModelSpec::dir`].
pub const MODELS_DIR_ENV: &str = "EGR_MODELS_DIR";

/// Where a candidate came from, as it is written in an error.
const SOURCE_ENV: &str = "EGR_MODELS_DIR";
const SOURCE_CHECKOUT: &str = "checkout";
const SOURCE_XDG: &str = "XDG";

/// One place model subdirectories are looked for: a models ROOT, not a model.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// The root, or empty when the source cannot be computed at all (neither
    /// `XDG_DATA_HOME` nor `HOME` is set).
    pub path: PathBuf,
    pub source: &'static str,
    /// `true` when `path` is an existing directory.
    pub present: bool,
}

/// Every candidate root in priority order, with its presence checked once.
pub fn candidates() -> Vec<Candidate> {
    let env_root = std::env::var_os(MODELS_DIR_ENV)
        .filter(|v| !v.is_empty())
        .map(|v| expand_tilde(Path::new(&v)));
    let checkout = crate::repo_root().join("models");
    let xdg = xdg_models();
    vec![
        Candidate {
            present: env_root.as_deref().is_some_and(Path::is_dir),
            path: env_root.unwrap_or_default(),
            source: SOURCE_ENV,
        },
        Candidate {
            present: checkout.is_dir(),
            path: checkout,
            source: SOURCE_CHECKOUT,
        },
        Candidate {
            present: xdg.as_deref().is_some_and(Path::is_dir),
            path: xdg.unwrap_or_default(),
            source: SOURCE_XDG,
        },
    ]
}

/// A model's artifact directory, or a refusal naming every path tried.
///
/// `staged` answers "are this model's own files in this directory" — the
/// registry entry knows its files, this module does not. It is what makes the
/// walk per model: a directory with the right NAME but no artifacts is not a
/// model, and treating it as one is how a checkout shadows a real install.
///
/// `EGR_MODELS_DIR` is checked for existence and then used without consulting
/// `staged`: a pin names a location, and the artifact error that follows names
/// the file, which is more useful than a list of places the caller did not ask
/// about.
pub fn model_dir(
    model: &str,
    leaf: &str,
    per_model_env: Option<&str>,
    staged: &dyn Fn(&Path) -> bool,
) -> Result<PathBuf> {
    pick(&candidates(), model, leaf, per_model_env, staged)
}

/// [`model_dir`] with the candidate list handed in: every branch is testable
/// without process-global environment (§ the tests).
fn pick(
    all: &[Candidate],
    model: &str,
    leaf: &str,
    per_model_env: Option<&str>,
    staged: &dyn Fn(&Path) -> bool,
) -> Result<PathBuf> {
    if let Some(pin) = all.first().filter(|c| !c.path.as_os_str().is_empty()) {
        if !pin.present {
            return Err(anyhow::Error::new(refusal(
                all,
                Some((model, leaf, per_model_env)),
                Some(&format!(
                    "{MODELS_DIR_ENV}={} is not a directory — refusing to fall back to a \
                     different one, because different weights hash differently and the model \
                     identity the swap gate compares would change silently",
                    pin.path.display()
                )),
            )));
        }
        return Ok(join_leaf(&pin.path, leaf));
    }
    for candidate in &all[1..] {
        if !candidate.present {
            continue;
        }
        let dir = join_leaf(&candidate.path, leaf);
        if staged(&dir) {
            return Ok(dir);
        }
    }
    Err(anyhow::Error::new(refusal(
        all,
        Some((model, leaf, per_model_env)),
        None,
    )))
}

/// The models root: the first usable candidate, `EGR_MODELS_DIR` hard.
///
/// Root-level only, for "where does an install put weights" and for the
/// fallback path a caller NAMES in a message. Artifact lookups use
/// [`model_dir`], which is per model.
pub fn models_root() -> Result<PathBuf> {
    pick_root(&candidates())
}

fn pick_root(all: &[Candidate]) -> Result<PathBuf> {
    if let Some(pin) = all.first().filter(|c| !c.path.as_os_str().is_empty()) {
        if !pin.present {
            return Err(anyhow::Error::new(refusal(
                all,
                None,
                Some(&format!(
                    "{MODELS_DIR_ENV}={} is not a directory",
                    pin.path.display()
                )),
            )));
        }
        return Ok(pin.path.clone());
    }
    for candidate in &all[1..] {
        if candidate.present {
            return Ok(candidate.path.clone());
        }
    }
    Err(anyhow::Error::new(refusal(all, None, None)))
}

/// [`model_dir`] without the refusal: the path to NAME, not to load from.
///
/// `ModelSpec::dir` must stay infallible (readiness probes and fixtures call
/// it), so it asks here; every OPEN path uses [`model_dir`] through
/// `ModelSpec::dir_or_refuse` instead. When nothing is staged the answer is
/// `<first present root>/<leaf>` — normally the checkout or the XDG location,
/// so a downstream "missing at <path>" is actionable.
pub fn model_dir_lenient(leaf: &str, staged: &dyn Fn(&Path) -> bool) -> PathBuf {
    pick_lenient(&candidates(), leaf, staged)
}

fn pick_lenient(all: &[Candidate], leaf: &str, staged: &dyn Fn(&Path) -> bool) -> PathBuf {
    let mut first_real: Option<&Path> = None;
    for candidate in all.iter().filter(|c| c.present) {
        let dir = join_leaf(&candidate.path, leaf);
        if staged(&dir) {
            return dir;
        }
        if first_real.is_none() {
            first_real = Some(candidate.path.as_path());
        }
    }
    match first_real {
        Some(root) => join_leaf(root, leaf),
        None => xdg_models()
            .unwrap_or_else(|| PathBuf::from("models"))
            .join(leaf),
    }
}

/// `$XDG_DATA_HOME/egr/models`, else `$HOME/.local/share/egr/models`.
///
/// `None` only when neither variable is set. A relative `XDG_DATA_HOME` is
/// ignored (the spec says it must be absolute); falling back to `$HOME` is what
/// every other tool does with a relative value.
pub fn xdg_models() -> Option<PathBuf> {
    xdg_models_from(
        std::env::var_os("XDG_DATA_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
}

fn xdg_models_from(xdg_data_home: Option<&OsStr>, home: Option<&OsStr>) -> Option<PathBuf> {
    let base = xdg_data_home
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            home.filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".local").join("share"))
        })?;
    Some(base.join("egr").join("models"))
}

/// Expand a leading `~` or `~/…` against `$HOME`; anything else is unchanged.
///
/// An env var is not a shell word, so `EGR_MODELS_DIR=~/models` would otherwise
/// be a directory literally named `~`. `~user` forms are left alone: resolving
/// another account's home needs a passwd lookup, and a guess is worse than a
/// path the user can see.
fn expand_tilde(path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    let Some(rest) = text.strip_prefix('~') else {
        return path.to_path_buf();
    };
    if !(rest.is_empty() || rest.starts_with('/')) {
        return path.to_path_buf();
    }
    match std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        Some(home) => PathBuf::from(home).join(rest.trim_start_matches('/')),
        None => path.to_path_buf(),
    }
}

fn join_leaf(root: &Path, leaf: &str) -> PathBuf {
    if leaf.is_empty() {
        root.to_path_buf()
    } else {
        root.join(leaf)
    }
}

/// One line per candidate, with the model's directory under it: the exact set
/// of paths the walk just stat-ed.
fn tried_lines(all: &[Candidate], leaf: &str) -> String {
    all.iter()
        .enumerate()
        .map(|(i, c)| {
            let n = i + 1;
            if c.path.as_os_str().is_empty() {
                return format!("  {n}. {} (unset)", c.source);
            }
            let dir = join_leaf(&c.path, leaf);
            let what = if leaf.is_empty() { "the root" } else { leaf };
            if c.present {
                format!("  {n}. {} ({})", dir.display(), c.source)
            } else {
                format!(
                    "  {n}. {} ({}; {what} is absent)",
                    dir.display(),
                    c.source
                )
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn refusal(
    all: &[Candidate],
    model: Option<(&str, &str, Option<&str>)>,
    headline: Option<&str>,
) -> MissingArtifacts {
    let (subject, leaf, per_model) = match model {
        Some((model, leaf, env)) => (
            format!("`{model}` is not staged: no artifact directory was found"),
            leaf,
            env,
        ),
        None => ("no models directory".to_string(), "", None),
    };
    let headline = headline.map(|h| format!("{h}.\n")).unwrap_or_default();
    let xdg = all
        .get(2)
        .filter(|c| !c.path.as_os_str().is_empty())
        .map(|c| c.path.display().to_string())
        .unwrap_or_else(|| "$XDG_DATA_HOME/egr/models".to_string());
    let per_model = match per_model {
        Some(env) => format!(" ({env} still overrides this model's directory alone)"),
        None => String::new(),
    };
    let stage = if leaf.is_empty() {
        "the artifacts".to_string()
    } else {
        format!("`{leaf}/`")
    };
    MissingArtifacts {
        message: format!(
            "{headline}{subject}: tried, in order\n{}\n\
             fix: set {MODELS_DIR_ENV} to the directory that holds f2llm80/, hs-rerank-1/ and \
             potion/ (a checkout's is <repo>/models), or stage {stage} under {xdg}{per_model}",
            tried_lines(all, leaf)
        ),
        hint: format!(
            "set {MODELS_DIR_ENV} to the directory holding f2llm80/, hs-rerank-1/ and potion/, \
             or stage the artifacts under {xdg}"
        ),
    }
}

/// A refusal that knows its own remedy.
///
/// The `--json` contract (§7.4, constraint 10) puts an actionable `hint` beside
/// every failure; without a TYPE there, `hint_from_chain` falls through to
/// "run with --help for usage", which sends an agent to the wrong place for a
/// missing-weights problem. The hint is built beside the message so the flag
/// it names cannot drift from the text that lists the paths.
#[derive(Debug)]
pub struct MissingArtifacts {
    message: String,
    hint: String,
}

impl MissingArtifacts {
    pub fn hint(&self) -> &str {
        &self.hint
    }
}

impl std::fmt::Display for MissingArtifacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for MissingArtifacts {}

#[cfg(test)]
mod tests;
