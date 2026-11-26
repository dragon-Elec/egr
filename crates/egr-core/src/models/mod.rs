//! Model registry (SPEC §5.4): one entry per model, consulted by everything.
//!
//! Module map:
//!   - `registry` — the table, its accessors, and each model's identity fn.
//!   - `root` — where the artifact directories are, resolved at RUN time
//!     (`EGR_MODELS_DIR` → checkout → XDG), so a binary run outside its build
//!     tree still finds the weights.

pub mod registry;
pub mod root;

pub(crate) use registry::ModelSpec;
