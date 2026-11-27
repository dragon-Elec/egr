//! Which runtime a command may use against THIS index — the anti-mixing gate.
//!
//! `model_id` excludes the runtime on purpose (same weights, same ceremony ⇒
//! same identity; SPEC §2.5), so before this module nothing stopped
//! `--infer-runtime` from flipping between two runs over one `vectors.bin`.
//! Burn stores f32 and ort stores int8; the two populations measure **~0.95
//! cosine apart**, which is not a ranking difference, it is a different space.
//! One file holding both silently degrades every query while every command
//! reports success.
//!
//! The gate is therefore the index's `meta.runtime`, written by `index`
//! (index.rs) and read here:
//!
//!   1. An explicit `--infer-runtime` / `EGR_INFER_RUNTIME` is obeyed — and if
//!      it contradicts the recorded runtime the run is REFUSED, naming both and
//!      the two fixes. No silent downgrade, no re-embed of half an index.
//!   2. The recorded runtime is the authority for every open (`search`, and
//!      `index` on an existing tree).
//!   3. A pre-recording index has no `runtime` row. It is treated as `ort`:
//!      that was the default for every shipped run, and refusing would break
//!      every existing index. Residual, stated: `index --infer-runtime burn`
//!      was runnable before this change (it is how the GPU numbers were
//!      measured), so a burn-built legacy index is indistinguishable from an
//!      ort one. That is a compatibility trade, not a claim about what is on
//!      disk; `egr index --force` removes the ambiguity for good.
//!   4. A FRESH index (no `database`) resolves through
//!      [`RuntimeKind::resolved_embedder`] — explicit, else burn when the box
//!      can run it, else ort with one stderr line.
//!
//! `drop` reads the value but does not gate on it: it never embeds, and the
//! EGR2 rowid map rebuild is runtime-blind. Refusing an operator's recovery
//! command because an unrelated env var is set would not protect any vector.

use anyhow::{Result, bail};
use std::path::Path;

use crate::infer::RuntimeKind;
use crate::store;

/// The refusal: two runtimes, one index. Carries its own `hint` so the JSON
/// envelope names both remedies instead of the generic model-swap advice.
#[derive(Debug)]
pub(crate) struct RuntimeMismatch {
    /// `None` = a pre-recording index, treated as ort.
    pub recorded: Option<RuntimeKind>,
    pub requested: RuntimeKind,
}

impl std::fmt::Display for RuntimeMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.recorded {
            Some(r) => write!(
                f,
                "index was built with runtime '{}', but this run resolved '{}'. Refusing to \
                 mix vector populations: burn (f32) and ort (int8) vectors measure ~0.95 \
                 cosine apart, and the model identity deliberately excludes the runtime.",
                r.as_str(),
                self.requested.as_str()
            ),
            None => write!(
                f,
                "index was built before runtimes were recorded, so it is treated as 'ort'; \
                 this run resolved '{}'. Refusing to mix vector populations: burn (f32) and \
                 ort (int8) vectors measure ~0.95 cosine apart.",
                self.requested.as_str()
            ),
        }
    }
}

impl std::error::Error for RuntimeMismatch {}

impl RuntimeMismatch {
    pub(crate) fn hint(&self) -> String {
        match self.recorded {
            Some(r) => format!(
                "keep this index with `--infer-runtime {}`, or rebuild it on '{}' with \
                 `egr index --force --infer-runtime {}`",
                r.as_str(),
                self.requested.as_str(),
                self.requested.as_str()
            ),
            None => format!(
                "keep the compatibility default with `--infer-runtime ort`, or rebuild with \
                 `egr index --force --infer-runtime {}` if this index really was burn-built",
                self.requested.as_str()
            ),
        }
    }
}

/// An explicit pin, if one was given. A junk value is an error, never a
/// fallback (`RuntimeKind::resolved` owns that rule and the message).
fn explicit() -> Option<Result<RuntimeKind>> {
    std::env::var("EGR_INFER_RUNTIME")
        .ok()
        .map(|_| RuntimeKind::resolved())
}

/// The runtime an OPEN of an existing index must use.
///
/// Also the path `index` takes when its root already holds an index and
/// `--force` was not given: a plain increment must run on the runtime that
/// produced the vectors it is appending to.
pub(crate) fn existing(root: &Path) -> Result<RuntimeKind> {
    let Some(st) = store::Store::open_existing(root)? else {
        bail!(
            "not indexed: {} — run `egr index <path>` first",
            root.display()
        );
    };
    let recorded = st.stored_runtime()?;
    let theirs = recorded.unwrap_or(RuntimeKind::Ort);
    match explicit() {
        Some(requested) => {
            let requested = requested?;
            if requested != theirs {
                return Err(RuntimeMismatch {
                    recorded,
                    requested,
                }
                .into());
            }
            Ok(requested)
        }
        // No pin: the index decides. Not `resolved_embedder()` — a fresh
        // auto-resolution must never re-decide an existing file's population.
        None => Ok(theirs),
    }
}

/// The runtime `index` must build with.
///
/// `--force` is a rebuild by definition: the old bytes are parked and the new
/// index gets a fresh `meta.runtime`, so an explicit pin may change it and an
/// unpinned run resolves afresh. Without `--force`, an existing index wins.
pub(crate) fn for_index(root: &Path, force: bool) -> Result<RuntimeKind> {
    if force {
        return RuntimeKind::resolved_embedder();
    }
    if !root.join("egr").join("index.db").is_file() {
        return RuntimeKind::resolved_embedder();
    }
    existing(root)
}
