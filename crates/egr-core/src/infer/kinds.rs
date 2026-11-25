//! The model-SHAPE vocabulary: how a runtime turns a token matrix into one
//! vector, and which extra graph inputs an export declares.
//!
//! Split out of `infer/mod.rs` at the 35 KB cap (pure move, no arm changed) and
//! re-exported there, so `crate::infer::{Pooling, GraphInputs}` still resolves.
//! Both are stated in the registry, per model, because they are the properties a
//! runtime cannot derive from the weights: a wrong pairing must fail at load,
//! not produce finite vectors with the wrong meaning.

/// How a model turns a token matrix into one vector. Stated in the registry so
/// a caller (and a doc reader) never has to open a backend to learn whether
/// `[row, len-1]` or a graph-level pool is the contract.
///
/// Two arms mean "the graph already pooled" and differ in WHAT it emits: a
/// cross-encoder's score ([`Pooling::GraphScalar`], a judge) and a pooled unit
/// vector a runtime may pass through ([`Pooling::GraphVector`]). Gemma's ort
/// export is neither — it pools AND MRL-slices inside its own session path
/// (`embedder.rs`), so it never consults this enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    /// Last REAL token: `[row, ids.len()-1]`, never the padded `max_len-1`
    /// (that is a pad position for every short row in a batch, and yields
    /// finite-but-wrong vectors with no error — the bug `f2llm.rs`'s header
    /// documents).
    LastToken,
    /// Mean over real tokens, computed in Rust after the model's output
    /// projection. gemma's burn port pools this way: the graph-pooled ort
    /// session is the same arithmetic, but burn has no graph to pool in, so
    /// the registry states the operation instead of the layer that ran it.
    Mean,
    /// The graph emits ONE pooled, unit-norm vector per row (`[batch, dim]`).
    /// A static embedding table (`potion-code-16m-v2`) ends in masked
    /// ReduceSum -> ReduceL2, so pooling it again produces the right SHAPE and
    /// the wrong meaning: `Mean` would average the vector's own components.
    /// The runtime passes the row through untouched.
    GraphVector,
    /// No model: blake3-seeded unit vectors (control arm, tests).
    Hash,
    /// The graph emits ONE SCALAR per row (`[batch, 1]`) — a cross-encoder's
    /// relevance score. There is nothing to pool, so this arm exists to let
    /// the registry state what the export does and to make every EMBEDDER
    /// path refuse the model by name (`ort_rt` serves `LastToken` and
    /// `GraphVector`, never this one).
    /// A model declaring this is a judge: it produces no vector, so it can
    /// never fill `vectors.bin` (`models/registry.rs` `Role`).
    GraphScalar,
}

/// Which extra graph inputs a model's ONNX export declares. Only the ort
/// runtime reads these; the flag lives on the spec because it is a property of
/// the *export*, not of the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphInputs {
    /// Feed `position_ids` (f2llm does; gemma's export does not take it).
    pub position_ids: bool,
    /// Feed zero-length `[0,512]` image/video/audio tensors. They are MANDATORY
    /// graph inputs of the gemma export; omitting them fails the session.
    pub zero_multimodal: bool,
}
