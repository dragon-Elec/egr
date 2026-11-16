//! Model registry (SPEC §5.4): one entry per model, consulted by everything.
//!
//! Module map:
//!   - `registry` — the table, its accessors, and each model's identity fn.

pub mod registry;

pub(crate) use registry::ModelSpec;
