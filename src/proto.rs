//! Wire protocol between an `egr` client and `egr serve` (SPEC §7.0).
//!
//! **Framing:** a 4-byte big-endian u32 length prefix, then UTF-8 JSON. One
//! frame in each direction.
//!
//! **One request per connection.** The client connects, writes one request,
//! reads one response, closes. Why not persistent: the daemon keeps no
//! per-client state, so a persistent connection would buy nothing but a
//! liveness state machine (a half-dead client holding a slot) and a drain step
//! at shutdown. The accept+connect pair measures tens of microseconds against a
//! 6.7 ms warm query (SPEC §2.1), so the choice is free and it makes every
//! request independent by construction — which is exactly the "no per-request
//! state" property the daemon must have.
//!
//! **JSON is hand-rolled.** There is no `serde_json` in the dependency graph
//! (`serde` is only there for `toml`'s derive path) and the AGENTS rule is no
//! new dependencies for a shape this small. The parser below is deliberately
//! narrow — objects, arrays, strings, numbers, bools, null, depth-limited — and
//! shared by both directions so the daemon cannot accept a shape the client
//! cannot produce, or vice versa.
//!
//! **The daemon is dumb about semantics** (SPEC §2.1): `texts` are already
//! ceremony-decorated by the client, so the daemon only tokenizes and runs the
//! session. `kind` is validated and carried for routing/diagnostics; it never
//! changes what the daemon computes, because any ceremony decision it made
//! could disagree with the client's §9.1 cache key.

use anyhow::{Context, Result, bail};

/// Protocol version. A mismatch is a clean refusal, never a best guess
/// (§2.1: "a clean refusal when model_id or protocol version disagrees").
pub const PROTO_VERSION: u32 = 1;

/// Upper bound on one frame. The largest legitimate request is one
/// `VecBatch::MAX` page of 64 chunks of ≤2000 chars (plus JSON escaping) and
/// the largest response is 64 × 768 × 4 bytes of floats in text form (~1 MB);
/// 64 MiB is two orders of magnitude of headroom and still refuses a length
/// prefix that would otherwise ask for a 4 GB allocation.
pub const MAX_FRAME: usize = 64 * 1024 * 1024;

/// Largest number of texts one `embed` request may carry. The client batches
/// at `VecBatch::MAX` = 64; the cap here is a protocol invariant, not a policy
/// knob.
pub const MAX_TEXTS: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EmbedKind {
    Query,
    Document,
}

impl EmbedKind {
    fn as_str(self) -> &'static str {
        match self {
            EmbedKind::Query => "query",
            EmbedKind::Document => "document",
        }
    }

    fn parse(s: &str) -> Result<Self> {
        match s {
            "query" => Ok(EmbedKind::Query),
            "document" => Ok(EmbedKind::Document),
            other => bail!("kind must be \"query\" or \"document\" (got {other:?})"),
        }
    }
}

#[derive(Debug)]
pub enum Request {
    Embed {
        texts: Vec<String>,
        kind: EmbedKind,
        /// The caller's `model_id`. Checked against the daemon's; a mismatch is
        /// refused instead of answered (two socket paths can only disagree if
        /// something overwrote one, and answering would mix models).
        model_id: Option<String>,
        /// Which runtime the caller wants this model loaded on (`ort`/`burn`).
        ///
        /// The residency key is `(model_id, runtime)`: the same weights can be
        /// held twice, and a burn client attaching to an ort resident would
        /// write vectors the rest of the index cannot compare against. `None`
        /// means this build's default, so an older client still works.
        runtime: Option<String>,
    },
    /// Cross-encoder scoring: ONE scalar per `(query, document)` pair.
    ///
    /// A scorer is not an embedder — it produces no vector, so it cannot fill
    /// `vectors.bin` and its identity never enters the index `model_id`. That
    /// is why this is a separate op rather than an `Embed` with a `kind`: the
    /// shapes differ (N texts → N vectors vs N pairs → N scalars) and
    /// conflating them would let a caller ask for the wrong one.
    ///
    /// `query` is carried once because a rerank scores many documents against
    /// the same query; the daemon re-applies the pair ceremony per document.
    Score {
        query: String,
        documents: Vec<String>,
        /// The caller's judge `model_id` (a `Role::Scorer` artifact). The
        /// daemon refuses an id it cannot open, listing what it holds.
        model_id: Option<String>,
        /// Which runtime the caller wants the scorer on. Part of the
        /// residency key, exactly as for `Embed`.
        runtime: Option<String>,
    },
    Ping,
    Stats,
    Shutdown,
}

#[derive(Debug)]
pub enum Response {
    Embed {
        vectors: Vec<Vec<f32>>,
        dim: u32,
        /// Texts the daemon's token cap cut in THIS batch (§9.8). The daemon
        /// is deliberately policy-free — it reports the number and keeps
        /// serving; the client owns the decision (refuse unless
        /// `--allow-truncation`), because only the client knows whether the
        /// text was a query or an indexed chunk.
        truncated: u64,
    },
    Score {
        /// One raw logit per input document, in request order. NOT
        /// probabilities: squashing them would compress the gaps that do the
        /// ranking, so the wire carries exactly what the model emitted.
        scores: Vec<f32>,
        /// Pairs the daemon's token cap cut. Same policy split as `Embed`:
        /// the daemon reports, the client decides.
        truncated: u64,
    },
    Ping {
        version: String,
        model_id: String,
        pid: u32,
        uptime_s: u64,
        dim: u32,
    },
    Stats {
        pid: u32,
        uptime_s: u64,
        rss_mb: u64,
        requests_served: u64,
        model_id: String,
        /// What this daemon is actually holding, one line per resident. Empty
        /// on a freshly started daemon: models are loaded on demand now, so
        /// "nothing resident" is a normal state, not an error.
        residents: Vec<crate::daemon::residents::ResidentInfo>,
    },
    Shutdown {
        ok: bool,
    },
    Error {
        message: String,
        hint: String,
    },
}

impl Response {
    /// Every error the daemon can emit carries the same actionable-hint shape
    /// the CLI uses on stdout (SPEC §7.4), so one client-side renderer covers
    /// both.
    pub fn error(message: impl Into<String>, hint: impl Into<String>) -> Self {
        Response::Error {
            message: message.into(),
            hint: hint.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Framing
// ---------------------------------------------------------------------------

pub fn write_frame<W: std::io::Write>(w: &mut W, body: &[u8]) -> Result<()> {
    anyhow::ensure!(
        body.len() <= MAX_FRAME,
        "frame too large: {} bytes (limit {MAX_FRAME})",
        body.len()
    );
    let len = (body.len() as u32).to_be_bytes();
    w.write_all(&len)?;
    w.write_all(body)?;
    w.flush()?;
    Ok(())
}

/// Read one frame, or `None` when the peer closed **before sending any byte**.
///
/// The distinction matters on the server: a client that connects and hangs up
/// (Ctrl-C mid-connect, a readiness probe, the daemon's own `accept` wake) is
/// not a request failure and must not be logged as one. A frame that starts and
/// then dies *is* truncated, and that stays an error.
pub fn read_frame_or_eof<R: std::io::Read>(r: &mut R) -> Result<Option<Vec<u8>>> {
    let mut len_buf = [0u8; 4];
    let mut got = 0usize;
    while got < len_buf.len() {
        match r.read(&mut len_buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e).context("read frame length"),
        }
    }
    if got == 0 {
        return Ok(None);
    }
    anyhow::ensure!(
        got == len_buf.len(),
        "truncated frame length ({got} of 4 bytes read)"
    );
    let len = u32::from_be_bytes(len_buf) as usize;
    anyhow::ensure!(len > 0, "empty frame (protocol violation)");
    anyhow::ensure!(
        len <= MAX_FRAME,
        "declared frame length {len} exceeds limit {MAX_FRAME} — refusing to allocate"
    );
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)
        .context("read frame body (truncated frame)")?;
    Ok(Some(buf))
}

/// One frame, where a peer that never started speaking is an error (the client
/// side: a daemon that closes without answering is a failed call).
pub fn read_frame<R: std::io::Read>(r: &mut R) -> Result<Vec<u8>> {
    read_frame_or_eof(r)?.context("connection closed before any request/response was sent")
}

// ---------------------------------------------------------------------------
// Request codec
// ---------------------------------------------------------------------------

pub fn encode_request(req: &Request) -> String {
    let mut out = String::new();
    out.push_str("{\"v\":");
    out.push_str(&PROTO_VERSION.to_string());
    match req {
        Request::Embed {
            texts,
            kind,
            model_id,
            runtime,
        } => {
            out.push_str(",\"op\":\"embed\",\"kind\":");
            out.push_str(&crate::commands::json_str(kind.as_str()));
            if let Some(rt) = runtime {
                out.push_str(",\"runtime\":");
                out.push_str(&crate::commands::json_str(rt));
            }
            if let Some(m) = model_id {
                out.push_str(",\"model_id\":");
                out.push_str(&crate::commands::json_str(m));
            }
            out.push_str(",\"texts\":[");
            for (i, t) in texts.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&crate::commands::json_str(t));
            }
            out.push_str("]}");
        }
        Request::Score {
            query,
            documents,
            model_id,
            runtime,
        } => {
            out.push_str(",\"op\":\"score\"");
            if let Some(m) = model_id {
                out.push_str(",\"model_id\":");
                out.push_str(&crate::commands::json_str(m));
            }
            if let Some(rt) = runtime {
                out.push_str(",\"runtime\":");
                out.push_str(&crate::commands::json_str(rt));
            }
            out.push_str(",\"query\":");
            out.push_str(&crate::commands::json_str(query));
            out.push_str(",\"documents\":[");
            for (i, t) in documents.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&crate::commands::json_str(t));
            }
            out.push_str("]}");
        }
        Request::Ping => out.push_str(",\"op\":\"ping\"}"),
        Request::Stats => out.push_str(",\"op\":\"stats\"}"),
        Request::Shutdown => out.push_str(",\"op\":\"shutdown\"}"),
    }
    out
}

pub fn decode_request(body: &[u8]) -> Result<Request> {
    let text = std::str::from_utf8(body).context("request is not UTF-8")?;
    let v = parse(text)?;
    let obj = v.as_obj().context("request must be a JSON object")?;
    let op = obj
        .iter()
        .find(|(k, _)| k == "op")
        .and_then(|(_, v)| v.as_str())
        .context("request has no string \"op\"")?;
    if let Some((_, ver)) = obj.iter().find(|(k, _)| k == "v") {
        let n = ver.as_f64().context("\"v\" must be a number")?;
        if n as u32 != PROTO_VERSION {
            bail!(
                "protocol version {n} is not {PROTO_VERSION} — this client/daemon pair is \
                 incompatible; stop the daemon (`egr serve --stop`) and retry"
            );
        }
    }
    match op {
        "embed" => {
            let texts = string_array(obj, "texts", "embed request has no \"texts\" array")?;
            let kind = obj
                .iter()
                .find(|(k, _)| k == "kind")
                .and_then(|(_, v)| v.as_str())
                .context("embed request has no string \"kind\"")
                .and_then(EmbedKind::parse)?;
            Ok(Request::Embed {
                texts,
                kind,
                model_id: opt_string(obj, "model_id")?,
                runtime: opt_string(obj, "runtime")?,
            })
        }
        "score" => {
            let query = obj
                .iter()
                .find(|(k, _)| k == "query")
                .and_then(|(_, v)| v.as_str())
                .context("score request has no string \"query\"")?
                .to_string();
            let documents =
                string_array(obj, "documents", "score request has no \"documents\" array")?;
            anyhow::ensure!(
                !documents.is_empty(),
                "score request carries no documents — a scorer needs at least one pair"
            );
            Ok(Request::Score {
                query,
                documents,
                model_id: opt_string(obj, "model_id")?,
                runtime: opt_string(obj, "runtime")?,
            })
        }
        "ping" => Ok(Request::Ping),
        "stats" => Ok(Request::Stats),
        "shutdown" => Ok(Request::Shutdown),
        other => bail!("unknown op {other:?} (expected embed, score, ping, stats or shutdown)"),
    }
}

/// Read a `Vec<String>` field, enforcing [`MAX_TEXTS`] BEFORE allocating — a
/// length prefix is attacker-controlled, and a 4 GB `with_capacity` is a
/// denial of service, not a parse error.
fn string_array(obj: &[(String, Value)], key: &str, missing: &str) -> Result<Vec<String>> {
    let v = obj
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .context(missing.to_string())?;
    let arr = v
        .as_arr()
        .with_context(|| format!("\"{key}\" must be an array"))?;
    anyhow::ensure!(
        arr.len() <= MAX_TEXTS,
        "too many entries in {key}: {} (limit {MAX_TEXTS})",
        arr.len()
    );
    let mut out = Vec::with_capacity(arr.len());
    for (i, t) in arr.iter().enumerate() {
        out.push(
            t.as_str()
                .with_context(|| format!("{key}[{i}] must be a string"))?
                .to_string(),
        );
    }
    Ok(out)
}

/// An optional string field. Absent and `null` both mean `None`; a non-string
/// present value is an error rather than a silent `None`.
fn opt_string(obj: &[(String, Value)], key: &str) -> Result<Option<String>> {
    obj.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| {
            v.as_str()
                .with_context(|| format!("\"{key}\" must be a string"))
                .map(str::to_string)
        })
        .transpose()
}

// ---------------------------------------------------------------------------
// Response codec
// ---------------------------------------------------------------------------

pub fn encode_response(resp: &Response) -> Result<String> {
    let mut out = String::new();
    match resp {
        Response::Embed {
            vectors,
            dim,
            truncated,
        } => {
            out.push_str("{\"vectors\":[");
            for (i, v) in vectors.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('[');
                for (j, x) in v.iter().enumerate() {
                    // A non-finite float cannot be JSON, and silently writing
                    // `null` (or 0) would be the worst kind of corruption: a
                    // vector that looks real. Refuse instead.
                    anyhow::ensure!(
                        x.is_finite(),
                        "refusing to send a non-finite vector component ({x}) at row {i}"
                    );
                    if j > 0 {
                        out.push(',');
                    }
                    // `Display` for f32 is the shortest round-trip decimal and
                    // never uses exponent form, so it is always valid JSON.
                    out.push_str(&x.to_string());
                }
                out.push(']');
            }
            // Always present, 0 on a clean batch: the same zeros contract the
            // CLI JSON uses, so a client can read "nothing was cut" as a fact
            // rather than infer it from an absent key.
            out.push_str(&format!("],\"dim\":{dim},\"truncated\":{truncated}}}"));
        }
        Response::Ping {
            version,
            model_id,
            pid,
            uptime_s,
            dim,
        } => out.push_str(&format!(
            "{{\"version\":{},\"model_id\":{},\"pid\":{pid},\"uptime_s\":{uptime_s},\"dim\":{dim}}}",
            crate::commands::json_str(version),
            crate::commands::json_str(model_id)
        )),
        Response::Stats {
            pid,
            uptime_s,
            rss_mb,
            requests_served,
            model_id,
            residents,
        } => {
            let rows: Vec<String> = residents
                .iter()
                .map(|r| {
                    format!(
                        "{{\"model\":{},\"kind\":{},\"model_id\":{},\"idle_s\":{}}}",
                        crate::commands::json_str(&r.label),
                        crate::commands::json_str(r.kind),
                        crate::commands::json_str(&r.model_id),
                        r.idle_s
                    )
                })
                .collect();
            out.push_str(&format!(
                "{{\"pid\":{pid},\"uptime_s\":{uptime_s},\"rss_mb\":{rss_mb},\
                 \"requests_served\":{requests_served},\"model_id\":{},\
                 \"residents\":[{}]}}",
                crate::commands::json_str(model_id),
                rows.join(",")
            ))
        }
        Response::Score { scores, truncated } => {
            out.push_str("{\"scores\":[");
            for (i, x) in scores.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                // Same refusal as a vector component: a non-finite logit cannot
                // be JSON, and emitting 0 or null would look like a real score.
                anyhow::ensure!(
                    x.is_finite(),
                    "refusing to send a non-finite score ({x}) at row {i}"
                );
                out.push_str(&x.to_string());
            }
            out.push_str(&format!("],\"truncated\":{truncated}}}"));
        }
        Response::Shutdown { ok } => out.push_str(&format!("{{\"ok\":{ok}}}")),
        Response::Error { message, hint } => out.push_str(&format!(
            "{{\"error\":{{\"message\":{},\"hint\":{}}}}}",
            crate::commands::json_str(message),
            crate::commands::json_str(hint)
        )),
    }
    Ok(out)
}

pub fn decode_response(body: &[u8]) -> Result<Response> {
    let text = std::str::from_utf8(body).context("response is not UTF-8")?;
    let v = parse(text)?;
    let obj = v.as_obj().context("response must be a JSON object")?;
    let field = |name: &str| obj.iter().find(|(k, _)| k == name).map(|(_, v)| v);

    if let Some((_, err)) = obj.iter().find(|(k, _)| k == "error") {
        let e = err.as_obj().context("\"error\" must be an object")?;
        let get = |n: &str| {
            e.iter()
                .find(|(k, _)| k == n)
                .and_then(|(_, v)| v.as_str())
                .unwrap_or_default()
                .to_string()
        };
        return Ok(Response::Error {
            message: get("message"),
            hint: get("hint"),
        });
    }
    if let Some((_, vecs)) = obj.iter().find(|(k, _)| k == "vectors") {
        let arr = vecs.as_arr().context("\"vectors\" must be an array")?;
        let mut vectors = Vec::with_capacity(arr.len());
        for (i, row) in arr.iter().enumerate() {
            let row = row
                .as_arr()
                .with_context(|| format!("vectors[{i}] must be an array"))?;
            let mut v = Vec::with_capacity(row.len());
            for (j, x) in row.iter().enumerate() {
                v.push(
                    x.as_f64()
                        .with_context(|| format!("vectors[{i}][{j}] must be a number"))?
                        as f32,
                );
            }
            vectors.push(v);
        }
        let dim = field("dim")
            .and_then(|v| v.as_f64())
            .context("embed response has no numeric \"dim\"")? as u32;
        // Absent means 0: a pre-truncation-field daemon is still a working
        // daemon (the field is additive, not a protocol version bump), and
        // "no field" cannot be distinguished from "nothing was cut" in a way
        // that would ever matter — an older daemon never cut silently, it
        // warned on its own stderr.
        let truncated = field("truncated").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
        return Ok(Response::Embed {
            vectors,
            dim,
            truncated,
        });
    }
    if let Some((_, scores)) = obj.iter().find(|(k, _)| k == "scores") {
        let arr = scores.as_arr().context("\"scores\" must be an array")?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, x) in arr.iter().enumerate() {
            out.push(
                x.as_f64()
                    .with_context(|| format!("scores[{i}] must be a number"))?
                    as f32,
            );
        }
        // Absent means 0 for the same reason `truncated` does on Embed: the
        // field is additive, and "no field" cannot be confused with "nothing
        // was cut" in a way that changes a decision.
        let truncated = field("truncated").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
        return Ok(Response::Score {
            scores: out,
            truncated,
        });
    }
    if let Some((_, ok)) = obj.iter().find(|(k, _)| k == "ok") {
        return Ok(Response::Shutdown {
            ok: ok.as_bool().unwrap_or(false),
        });
    }
    // ping and stats: distinguish by the key that identifies them.
    if let Some((_, v)) = obj.iter().find(|(k, _)| k == "version") {
        return Ok(Response::Ping {
            version: v.as_str().unwrap_or_default().to_string(),
            model_id: field("model_id")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            pid: field("pid").and_then(|v| v.as_f64()).unwrap_or(0.0) as u32,
            uptime_s: field("uptime_s").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64,
            dim: field("dim").and_then(|v| v.as_f64()).unwrap_or(0.0) as u32,
        });
    }
    if obj.iter().any(|(k, _)| k == "requests_served") {
        return Ok(Response::Stats {
            pid: field("pid").and_then(|v| v.as_f64()).unwrap_or(0.0) as u32,
            uptime_s: field("uptime_s").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64,
            rss_mb: field("rss_mb").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64,
            requests_served: field("requests_served")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as u64,
            model_id: field("model_id")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            // An older daemon omits the array entirely; empty is the honest
            // reading ("this daemon does not report residents"), and every
            // consumer treats it as informational rather than load-bearing.
            residents: match field("residents") {
                Some(Value::Arr(items)) => items
                    .iter()
                    .filter_map(|v| match v {
                        Value::Obj(fields) => {
                            let get = |k: &str| {
                                fields.iter().find(|(f, _)| f == k).map(|(_, v)| v.clone())
                            };
                            Some(crate::daemon::residents::ResidentInfo {
                                label: get("model").and_then(|v| match v {
                                    Value::Str(s) => Some(s),
                                    _ => None,
                                })?,
                                kind: match get("kind").and_then(|v| match v {
                                    Value::Str(s) => Some(s),
                                    _ => None,
                                }) {
                                    Some(ref k) if k == "scorer" => "scorer",
                                    Some(ref k) if k == "embedder" => "embedder",
                                    // Anything else (including "embedder") is
                                    // shown as resident rather than dropped: the
                                    // table exists to say WHAT is loaded, and
                                    // hiding an unfamiliar entry would make a
                                    // newer daemon look emptier than it is. The
                                    // distinction is reported by the daemon in
                                    // the raw field; `status` keeps this static
                                    // set so the struct stays allocation-free.
                                    _ => "resident",
                                },
                                model_id: get("model_id").and_then(|v| match v {
                                    Value::Str(s) => Some(s),
                                    _ => None,
                                })?,
                                runtime: match get("runtime").and_then(|v| match v {
                                    Value::Str(s) => Some(s),
                                    _ => None,
                                }) {
                                    Some(ref r) if r == "burn" => "burn",
                                    _ => "ort",
                                },
                                idle_s: get("idle_s")
                                    .and_then(|v| match v {
                                        Value::Num(n) => Some(n as u64),
                                        _ => None,
                                    })
                                    .unwrap_or(0),
                            })
                        }
                        _ => None,
                    })
                    .collect(),
                _ => Vec::new(),
            },
        });
    }
    bail!("unrecognised response object: {text:.200}")
}

// ---------------------------------------------------------------------------
// Minimal JSON reader (objects, arrays, strings, numbers, bool, null)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

impl Value {
    pub fn as_obj(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Obj(o) => Some(o),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

/// Deepest nesting accepted. Requests are 2 levels deep (`texts`); a limit well
/// above that still refuses a hostile document that would recurse the stack.
const MAX_DEPTH: usize = 16;

pub fn parse(text: &str) -> Result<Value> {
    let mut p = Parser {
        b: text.as_bytes(),
        i: 0,
    };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    anyhow::ensure!(
        p.i == p.b.len(),
        "trailing bytes after JSON value at offset {}",
        p.i
    );
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn expect(&mut self, c: u8) -> Result<()> {
        anyhow::ensure!(
            self.peek() == Some(c),
            "expected {:?} at offset {}",
            c as char,
            self.i
        );
        self.i += 1;
        Ok(())
    }

    fn value(&mut self, depth: usize) -> Result<Value> {
        anyhow::ensure!(depth <= MAX_DEPTH, "JSON nesting deeper than {MAX_DEPTH}");
        match self.peek() {
            None => bail!("unexpected end of JSON"),
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Value::Str(self.string()?)),
            Some(b't') => {
                self.literal(b"true")?;
                Ok(Value::Bool(true))
            }
            Some(b'f') => {
                self.literal(b"false")?;
                Ok(Value::Bool(false))
            }
            Some(b'n') => {
                self.literal(b"null")?;
                Ok(Value::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            Some(c) => bail!("unexpected byte {:?} at offset {}", c as char, self.i),
        }
    }

    fn literal(&mut self, want: &[u8]) -> Result<()> {
        anyhow::ensure!(
            self.b[self.i..].starts_with(want),
            "expected {:?} at offset {}",
            std::str::from_utf8(want).unwrap_or("?"),
            self.i
        );
        self.i += want.len();
        Ok(())
    }

    fn object(&mut self, depth: usize) -> Result<Value> {
        self.expect(b'{')?;
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Value::Obj(out));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            self.expect(b':')?;
            self.ws();
            let v = self.value(depth + 1)?;
            out.push((k, v));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Value::Obj(out));
                }
                _ => bail!("expected ',' or '}}' at offset {}", self.i),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Value::Arr(out));
        }
        loop {
            self.ws();
            out.push(self.value(depth + 1)?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Value::Arr(out));
                }
                _ => bail!("expected ',' or ']' at offset {}", self.i),
            }
        }
    }

    fn string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let start = self.i;
            while let Some(c) = self.peek() {
                if c == b'"' || c == b'\\' {
                    break;
                }
                anyhow::ensure!(c >= 0x20, "raw control byte in string at offset {}", self.i);
                self.i += 1;
            }
            // The run between escapes is UTF-8 by construction (we only cut at
            // ASCII quote/backslash), so this slice is valid.
            out.push_str(
                std::str::from_utf8(&self.b[start..self.i]).context("invalid UTF-8 in string")?,
            );
            match self.peek() {
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    self.escape(&mut out)?;
                }
                _ => bail!("unterminated string at offset {}", self.i),
            }
        }
    }

    fn escape(&mut self, out: &mut String) -> Result<()> {
        let c = self.peek().context("truncated escape")?;
        self.i += 1;
        match c {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{8}'),
            b'f' => out.push('\u{c}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let hi = self.hex4()?;
                let cp = if (0xD800..0xDC00).contains(&hi) {
                    // Surrogate pair: a lone high surrogate is invalid JSON.
                    anyhow::ensure!(
                        self.peek() == Some(b'\\') && self.b.get(self.i + 1) == Some(&b'u'),
                        "lone high surrogate \\u{hi:04x} in string"
                    );
                    self.i += 2;
                    let lo = self.hex4()?;
                    anyhow::ensure!(
                        (0xDC00..0xE000).contains(&lo),
                        "invalid low surrogate \\u{lo:04x}"
                    );
                    0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                } else {
                    anyhow::ensure!(
                        !(0xDC00..0xE000).contains(&hi),
                        "lone low surrogate \\u{hi:04x} in string"
                    );
                    hi
                };
                out.push(char::from_u32(cp).context("invalid unicode escape")?);
            }
            other => bail!(
                "invalid escape \\{} at offset {}",
                other as char,
                self.i - 1
            ),
        }
        Ok(())
    }

    fn hex4(&mut self) -> Result<u32> {
        let mut n = 0u32;
        for _ in 0..4 {
            let c = self.peek().context("truncated \\u escape")?;
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => bail!("bad hex digit in \\u escape at offset {}", self.i),
            };
            n = n * 16 + d as u32;
            self.i += 1;
        }
        Ok(n)
    }

    fn number(&mut self) -> Result<Value> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.i += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).context("number is not ASCII")?;
        let n: f64 = s
            .parse()
            .with_context(|| format!("invalid number {s:?} at offset {start}"))?;
        Ok(Value::Num(n))
    }
}

#[cfg(test)]
mod tests;
