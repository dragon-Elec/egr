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
        } => {
            out.push_str(",\"op\":\"embed\",\"kind\":");
            out.push_str(&crate::commands::json_str(kind.as_str()));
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
            let texts_v = obj
                .iter()
                .find(|(k, _)| k == "texts")
                .map(|(_, v)| v)
                .context("embed request has no \"texts\" array")?;
            let arr = texts_v.as_arr().context("\"texts\" must be an array")?;
            anyhow::ensure!(
                arr.len() <= MAX_TEXTS,
                "too many texts: {} (limit {MAX_TEXTS})",
                arr.len()
            );
            let mut texts = Vec::with_capacity(arr.len());
            for (i, t) in arr.iter().enumerate() {
                texts.push(
                    t.as_str()
                        .with_context(|| format!("texts[{i}] must be a string"))?
                        .to_string(),
                );
            }
            let kind = obj
                .iter()
                .find(|(k, _)| k == "kind")
                .and_then(|(_, v)| v.as_str())
                .context("embed request has no string \"kind\"")
                .and_then(EmbedKind::parse)?;
            let model_id = obj
                .iter()
                .find(|(k, _)| k == "model_id")
                .map(|(_, v)| {
                    v.as_str()
                        .context("\"model_id\" must be a string")
                        .map(str::to_string)
                })
                .transpose()?;
            Ok(Request::Embed {
                texts,
                kind,
                model_id,
            })
        }
        "ping" => Ok(Request::Ping),
        "stats" => Ok(Request::Stats),
        "shutdown" => Ok(Request::Shutdown),
        other => bail!("unknown op {other:?} (expected embed, ping, stats or shutdown)"),
    }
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
        } => out.push_str(&format!(
            "{{\"pid\":{pid},\"uptime_s\":{uptime_s},\"rss_mb\":{rss_mb},\
             \"requests_served\":{requests_served},\"model_id\":{}}}",
            crate::commands::json_str(model_id)
        )),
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
mod tests {
    use super::*;

    fn roundtrip_request(req: &Request) -> Request {
        let body = encode_request(req);
        decode_request(body.as_bytes()).expect("decode own encoding")
    }

    #[test]
    fn embed_request_roundtrips_with_awkward_text() {
        let texts = vec![
            "plain".to_string(),
            "quotes \" and \\ backslash".to_string(),
            "newline\nand\ttab\r".to_string(),
            "unicode: héllo→ 漢字 🎯".to_string(),
            "\u{1}control".to_string(),
        ];
        let req = Request::Embed {
            texts: texts.clone(),
            kind: EmbedKind::Document,
            model_id: Some("f2llm-80m-q8:aaa:bbb".to_string()),
        };
        match roundtrip_request(&req) {
            Request::Embed {
                texts: got,
                kind,
                model_id,
            } => {
                assert_eq!(got, texts);
                assert_eq!(kind, EmbedKind::Document);
                assert_eq!(model_id.as_deref(), Some("f2llm-80m-q8:aaa:bbb"));
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn every_op_and_response_roundtrips() {
        assert!(matches!(roundtrip_request(&Request::Ping), Request::Ping));
        assert!(matches!(roundtrip_request(&Request::Stats), Request::Stats));
        assert!(matches!(
            roundtrip_request(&Request::Shutdown),
            Request::Shutdown
        ));
        assert!(matches!(
            roundtrip_request(&Request::Embed {
                texts: vec![],
                kind: EmbedKind::Query,
                model_id: None
            }),
            Request::Embed { .. }
        ));
        let responses = vec![
            Response::Ping {
                version: "0.5.2".into(),
                model_id: "stub-256".into(),
                pid: 42,
                uptime_s: 7,
                dim: 256,
            },
            Response::Stats {
                pid: 42,
                uptime_s: 7,
                rss_mb: 290,
                requests_served: 3,
                model_id: "stub-256".into(),
            },
            Response::Shutdown { ok: true },
            Response::error("boom \"x\"", "try again"),
        ];
        for r in responses {
            let body = encode_response(&r).unwrap();
            let back = decode_response(body.as_bytes()).unwrap();
            match (&r, &back) {
                (Response::Ping { pid: a, .. }, Response::Ping { pid: b, .. }) => assert_eq!(a, b),
                (Response::Stats { rss_mb: a, .. }, Response::Stats { rss_mb: b, .. }) => {
                    assert_eq!(a, b)
                }
                (Response::Shutdown { ok: a }, Response::Shutdown { ok: b }) => assert_eq!(a, b),
                (Response::Error { message: a, .. }, Response::Error { message: b, .. }) => {
                    assert_eq!(a, b)
                }
                _ => panic!("variant drift: {r:?} vs {back:?}"),
            }
        }
    }

    /// The payload that matters: a full 64-row page at the widest dim, with
    /// values including negatives, tiny magnitudes and `-0.0`.
    #[test]
    fn large_vector_payload_roundtrips_exactly() {
        let dim = 768usize;
        let mut vectors = Vec::with_capacity(crate::store::VecBatch::MAX);
        for row in 0..crate::store::VecBatch::MAX {
            let mut v = Vec::with_capacity(dim);
            for d in 0..dim {
                // Deterministic, wide range, and exactly representable in f32.
                let x = ((row * 7919 + d * 104729) % 4096) as f32 / 2048.0 - 1.0;
                v.push(if d == 0 { -0.0 } else { x });
            }
            vectors.push(v);
        }
        let encoded = encode_response(&Response::Embed {
            vectors: vectors.clone(),
            dim: dim as u32,
            truncated: 0,
        })
        .expect("encode");
        assert!(
            encoded.len() > 400_000,
            "expected a large payload, got {} bytes",
            encoded.len()
        );
        // Fits comfortably inside the frame limit.
        assert!(encoded.len() < MAX_FRAME);
        match decode_response(encoded.as_bytes()).unwrap() {
            Response::Embed {
                vectors: got,
                dim: d,
                truncated,
            } => {
                assert_eq!(d as usize, dim);
                assert_eq!(got, vectors, "f32 values must survive JSON exactly");
                assert_eq!(truncated, 0, "key must round-trip even when zero");
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn framing_reports_truncation_and_oversize() {
        let body = encode_request(&Request::Ping);
        let mut framed = Vec::new();
        write_frame(&mut framed, body.as_bytes()).unwrap();
        assert_eq!(&framed[..4], &(body.len() as u32).to_be_bytes());
        let mut r = framed.as_slice();
        assert_eq!(read_frame(&mut r).unwrap(), body.as_bytes());

        // Truncated body.
        let mut r = &framed[..framed.len() - 1];
        assert!(read_frame(&mut r).is_err());

        // A length prefix that would allocate 4 GB is refused unread.
        let mut hostile = ((MAX_FRAME + 1) as u32).to_be_bytes().to_vec();
        hostile.extend_from_slice(b"{}");
        assert!(read_frame(&mut hostile.as_slice()).is_err());

        // Zero-length frame is a protocol violation, not an empty request.
        let mut zero = 0u32.to_be_bytes().to_vec();
        zero.push(0);
        assert!(read_frame(&mut zero.as_slice()).is_err());
    }

    #[test]
    fn version_and_kind_mismatches_are_refused_with_a_reason() {
        let bad_v = br#"{"v":99,"op":"ping"}"#;
        let err = decode_request(bad_v).unwrap_err().to_string();
        assert!(err.contains("protocol version 99"), "{err}");
        let bad_kind = br#"{"v":1,"op":"embed","texts":["x"],"kind":"passage"}"#;
        let err = decode_request(bad_kind).unwrap_err().to_string();
        assert!(err.contains("kind must be"), "{err}");
        let no_op = br#"{"v":1}"#;
        assert!(decode_request(no_op).is_err());
        let not_json = b"GET / HTTP/1.1";
        assert!(decode_request(not_json).is_err());
        // Unknown ops must not be silently treated as ping.
        assert!(decode_request(br#"{"v":1,"op":"delete"}"#).is_err());
    }

    #[test]
    fn text_cap_is_enforced_before_allocation() {
        let texts: Vec<String> = (0..=MAX_TEXTS).map(|i| i.to_string()).collect();
        let body = encode_request(&Request::Embed {
            texts,
            kind: EmbedKind::Document,
            model_id: None,
        });
        let err = decode_request(body.as_bytes()).unwrap_err().to_string();
        assert!(err.contains("too many texts"), "{err}");
    }

    #[test]
    fn json_reader_handles_escapes_and_rejects_garbage() {
        assert_eq!(
            parse(r#"{"a":"\u00e9\ud83c\udfaf"}"#)
                .unwrap()
                .as_obj()
                .unwrap()[0]
                .1,
            Value::Str("é🎯".into())
        );
        assert!(parse(r#"{"a":"\ud800"}"#).is_err(), "lone high surrogate");
        assert!(parse("[1,2").is_err(), "unclosed array");
        assert!(parse("{} x").is_err(), "trailing garbage");
        assert!(parse(&"[".repeat(40)).is_err(), "depth must be bounded");
        assert_eq!(parse(" -1.5e3 ").unwrap(), Value::Num(-1500.0));
        assert_eq!(parse("null").unwrap(), Value::Null);
    }

    /// A response with a non-finite component cannot be represented in JSON;
    /// the encoder must refuse rather than emit an unparseable frame.
    #[test]
    fn non_finite_vectors_are_refused_not_emitted() {
        let r = Response::Embed {
            vectors: vec![vec![1.0, f32::NAN]],
            dim: 2,
            truncated: 0,
        };
        assert!(encode_response(&r).is_err());
    }
}
