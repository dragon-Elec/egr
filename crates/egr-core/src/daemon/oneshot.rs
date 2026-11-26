//! `egr-gpu --oneshot`: answer ONE request on stdin/stdout, then exit.
//!
//! Why this exists. The front end must not link burn (that is the 179 MB binary
//! and the 9m55s release edit, docs/ARCH-BUILD.md), but `egr quick` must still
//! answer on a box where no daemon is running, and a Python front end must be
//! able to embed without one at all. The daemon's answer used to be "load the
//! judge in-process", which needs burn in the front end; this is the
//! replacement: a child that loads the model, answers one `Score` or one
//! `Embed`, exits.
//!
//! It is the daemon's OWN machinery — `residents::*` resolves and loads
//! `(model_id, runtime)` exactly as a live daemon does, `worker::embed_response`
//! embeds and reports truncation, and `worker::score_response` applies the pair
//! ceremony — with a pipe instead of a socket and no lifetime instead of an idle
//! timer. A second implementation of scoring or embedding would be the drift
//! this repo forbids.
//!
//! Ceremony stays with the CLIENT (proto module docs): `texts` arrive already
//! decorated, so the child tokenizes and runs the session and adds nothing.
//!
//! Cost, stated because it is the reason this is a FALLBACK: the load is paid
//! per invocation — hs1 measured 1,126-1,576 ms on Vulkan plus its first
//! forward, an embedder ~578 ms cold (SPEC §2) — and an embed pays the tokenizer
//! and session for a single page. A running daemon is warm and stays the fast
//! path.

use anyhow::Result;
use std::io::Write;

use crate::proto::{self, Request, Response};

use super::residents;
use super::worker;

/// Serve one request — `Embed` or `Score` — from stdin, reply on stdout.
///
/// The frames are `egr-proto`'s, so the parent's client and a daemon client
/// speak the same wire format and the same decoder. Nothing else goes to
/// stdout — a stray line there would be read as a frame length.
pub fn serve_stdio() -> Result<()> {
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    // `read_frame`, not `read_frame_or_eof`: a oneshot child that never receives
    // a request is a client bug, and exiting 0 on it would tell the parent its
    // request "succeeded" with no bytes.
    let frame = proto::read_frame(&mut input)?;
    // A decode failure is ANSWERED, not raised: the daemon's listener replies to
    // a protocol error with one error frame (`server.rs`), and the oversized-page
    // refusal — `MAX_TEXTS` = 1024 texts, checked before allocating — is thrown
    // at exactly this step. Dying on stderr instead would reach the parent as a
    // truncated frame, a different shape for the same refusal.
    let resp = match proto::decode_request(&frame) {
        Ok(req) => answer(req),
        Err(e) => Response::error(
            format!("{e:#}"),
            "this is a protocol error; check the client version",
        ),
    };
    let body = proto::encode_response(&resp)?;
    proto::write_frame(&mut output, body.as_bytes())?;
    output.flush()?;
    Ok(())
}

/// One request in, one response out — the same dispatch the daemon's worker
/// uses, minus the queue (there is one caller and it is waiting on the pipe).
fn answer(req: Request) -> Response {
    match req {
        Request::Embed {
            texts,
            // `kind` is diagnostics only: the client already applied the
            // ceremony, so the child must not add any (see proto.rs).
            kind: _,
            model_id,
            runtime,
        } => {
            if texts.is_empty() {
                return Response::error("embed request with no texts", "send at least one text");
            }
            // No default here, by design. A live daemon defaults a nameless
            // Embed to `registry::pick`, because its `ping` advertises that
            // default. A one-shot child advertises nothing, so a fallback would
            // be a choice the parent never saw — and if the parent is indexing,
            // the vectors would enter an index under a model it did not name.
            let Some(model_id) = model_id else {
                return Response::error(
                    "`egr-gpu --oneshot` got an embed request with no model_id",
                    "name the model_id (the index's artifact hash, from `egr status --json`); \
                     a one-shot child has no advertised default to substitute",
                );
            };
            let mut residents = residents::Residents::new();
            match residents.embedder_of_request(Some(&model_id), runtime.as_deref()) {
                Ok(emb) => worker::embed_response(emb.as_mut(), &texts),
                // Same split the daemon reports: a permanent refusal (unknown
                // id, unsupported runtime, no GPU backend) fails identically on
                // a retry, so the hint must carry the remedy.
                Err(e) if residents::is_transient(&e) => Response::error(
                    format!("{e:#}"),
                    "the one-shot embedder could not load; re-run, and if it repeats the \
                     artifacts or the build are the problem",
                ),
                Err(e) => Response::error(
                    format!("{e:#}"),
                    residents::permanent_hint(&e).unwrap_or("this refusal will not change by retrying"),
                ),
            }
        }
        Request::Score {
            query,
            documents,
            model_id,
            runtime,
        } => {
            if documents.is_empty() {
                return Response::error(
                    "score request with no documents",
                    "send at least one (query, document) pair",
                );
            }
            let mut residents = residents::Residents::new();
            match residents.scorer_request(model_id.as_deref(), runtime.as_deref()) {
                Ok(scorer) => worker::score_response(scorer.as_mut(), &query, &documents),
                // The same transient/permanent split the daemon reports: the
                // parent quotes the hint to the user, so a missing Vulkan
                // adapter must not arrive as "try again".
                Err(e) if residents::is_transient(&e) => Response::error(
                    format!("{e:#}"),
                    "the one-shot scorer could not load; re-run, and if it repeats the \
                     artifacts or the build are the problem",
                ),
                Err(e) => Response::error(
                    format!("{e:#}"),
                    residents::permanent_hint(&e).unwrap_or("this refusal will not change by retrying"),
                ),
            }
        }
        // Named, not silently ignored: this binary exists for single requests,
        // and a caller that asks for `ping` has a version or wiring bug.
        other => Response::error(
            format!("`egr-gpu --oneshot` answers Score and Embed only (got {other:?})"),
            "this is an internal protocol; the front end sends Score and Embed requests",
        ),
    }
}
