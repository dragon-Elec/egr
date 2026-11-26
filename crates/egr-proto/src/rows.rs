//! The resident/servable wire rows (`ping` and `stats`), split out of
//! `lib.rs` at the 35,840 B cap. One direction each, encoder beside decoder so
//! the two halves of a field cannot drift.

use crate::Value;

/// Minimal JSON string escaper. Paths can contain quotes/backslashes and we
/// refuse to emit invalid JSON for a filename — that would break every
/// downstream parser silently.
pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// One optional counter, as JSON: a number, or `null` for "unknown".
///
/// `null` and `0` are different answers (constraint 6): a process that holds no
/// GPU memory holds 0 MB, while a `/proc` that cannot be read is unknown. Both
/// the daemon's encoder and the client's `status` renderer go through this one
/// function so the two cannot disagree about which spelling means which.
pub fn opt_u64(v: Option<u64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

/// One resident, as `stats` reports it.
///
/// RSS is deliberately absent: every resident shares one process heap and the
/// weights are mmap'd, so a per-model RSS figure would be a fabrication. The
/// daemon reports the process total plus this table of what is loaded.
#[derive(Clone, Debug)]
pub struct ResidentInfo {
    pub label: String,
    pub kind: &'static str,
    pub model_id: String,
    /// `ort` or `burn`. Part of the residency identity, not decoration: the
    /// same weights can be held twice and only one of the two produces
    /// vectors the index can compare.
    pub runtime: &'static str,
    pub idle_s: u64,
}

impl ResidentInfo {
    /// One JSON object for the `stats` wire. `runtime` is included because it
    /// IS the residency key: the same `model_id` can be resident on ort and on
    /// burn at once, and a decoder that has to default a missing field will
    /// label both `ort` (measured 2026-11-24). Lives in this file rather than
    /// `lib.rs` because the codec is at the 35 KB file cap.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"model\":{},\"kind\":{},\"model_id\":{},\"runtime\":{},\"idle_s\":{}}}",
            json_str(&self.label),
            json_str(self.kind),
            json_str(&self.model_id),
            json_str(self.runtime),
            self.idle_s
        )
    }

    /// Decode a `residents` array from a `stats` or `ping` reply.
    ///
    /// Absent, `null` or wrongly shaped is EMPTY, not an error: the field is
    /// additive rather than a protocol bump, so an older daemon omits it and
    /// every consumer treats the table as telemetry. A row missing `model` or
    /// `model_id` is dropped instead of invented — a resident with a guessed
    /// name would be worse than an absent one.
    ///
    /// Next to `to_json` on purpose: the two directions of one field stay in
    /// one file so they cannot drift.
    pub fn list_from_json(v: Option<&Value>) -> Vec<Self> {
        let Some(Value::Arr(items)) = v else {
            return Vec::new();
        };
        items.iter().filter_map(Self::one_from_json).collect()
    }

    fn one_from_json(v: &Value) -> Option<Self> {
        let Value::Obj(fields) = v else {
            return None;
        };
        let get = |k: &str| {
            fields
                .iter()
                .find(|(f, _)| f == k)
                .map(|(_, v)| v)
                .and_then(|v| v.as_str())
        };
        Some(Self {
            label: get("model")?.to_string(),
            // An unfamiliar kind is shown as `resident` rather than dropped:
            // the table exists to say WHAT is loaded, and hiding an entry makes
            // a newer daemon look emptier than it is.
            kind: match get("kind") {
                Some("scorer") => "scorer",
                Some("static") => "static",
                Some("embedder") => "embedder",
                _ => "resident",
            },
            model_id: get("model_id")?.to_string(),
            runtime: match get("runtime") {
                Some("burn") => "burn",
                _ => "ort",
            },
            idle_s: fields
                .iter()
                .find(|(f, _)| f == "idle_s")
                .and_then(|(_, v)| match v {
                    Value::Num(n) => Some(*n as u64),
                    _ => None,
                })
                .unwrap_or(0),
        })
    }
}

/// One embedder identity this daemon could load on demand, as `ping` reports it.
///
/// `ping` used to answer with the daemon's CONFIGURED DEFAULT embedder and
/// nothing else, and a client took that single id as the whole truth — so a
/// daemon already serving f2llm refused a gemma client outright, which sent it
/// to an in-process load (measured 2,428 ms). The daemon is multi-model; this is
/// the list that says so.
///
/// `runtime` is part of the triple because the residency key is
/// `(model_id, runtime)`: advertising gemma on `ort` to a client that resolved
/// `burn` would promise a resident that must not be reused.
#[derive(Clone, Debug)]
pub struct ServableModel {
    pub model_id: String,
    pub dim: u32,
    pub runtime: &'static str,
}

impl ServableModel {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"model_id\":{},\"dim\":{},\"runtime\":{}}}",
            json_str(&self.model_id),
            self.dim,
            json_str(self.runtime)
        )
    }

    /// Decode a `servable` array. Absent is EMPTY — an older daemon predates the
    /// field, and the caller then falls back to the single-model rule (see
    /// `RemoteEmbedder::connect`).
    pub fn list_from_json(v: Option<&Value>) -> Vec<Self> {
        let Some(Value::Arr(items)) = v else {
            return Vec::new();
        };
        items
            .iter()
            .filter_map(|v| {
                let Value::Obj(fields) = v else {
                    return None;
                };
                let get = |k: &str| {
                    fields
                        .iter()
                        .find(|(f, _)| f == k)
                        .map(|(_, v)| v)
                        .and_then(|v| v.as_str())
                };
                Some(Self {
                    model_id: get("model_id")?.to_string(),
                    dim: fields
                        .iter()
                        .find(|(f, _)| f == "dim")
                        .and_then(|(_, v)| match v {
                            Value::Num(n) => Some(*n as u32),
                            _ => None,
                        })
                        .unwrap_or(0),
                    runtime: match get("runtime") {
                        Some("burn") => "burn",
                        _ => "ort",
                    },
                })
            })
            .collect()
    }
}

