//! `egr-gpu --oneshot`: answer ONE request on stdin/stdout, then exit.
//!
//! Why this exists. The front end must not link burn (that is the 179 MB binary
//! and the 9m55s release edit, docs/ARCH-BUILD.md), but `egr quick` must still
//! answer on a box where no daemon is running. The daemon's answer used to be
//! "load the judge in-process", which needs burn in the front end; this is the
//! replacement: a child that loads the scorer, answers one `Score`, exits.
//!
//! It is the daemon's OWN machinery — `residents::scorer_request` resolves and
//! loads `(model_id, runtime)` exactly as a live daemon does, and
//! `worker::score_response` applies the pair ceremony and the truncation
//! report — with a pipe instead of a socket and no lifetime instead of an idle
//! timer. A second implementation of scoring would be the drift this repo
//! forbids.
//!
//! Cost, stated because it is the reason this is a FALLBACK: the load is paid
//! per invocation (hs1 measured 1,126-1,576 ms on Vulkan plus its first
//! forward). A running daemon is warm and stays the fast path.

use anyhow::Result;
use std::io::Write;

use crate::proto::{self, Request, Response};

use super::residents;
use super::worker;

/// Serve one `Score` request: read a frame from stdin, write a frame to stdout.
///
/// The frames are `egr-proto`'s, so the parent's client and a daemon client
/// speak the same wire format and the same decoder. Nothing else goes to
/// stdout — a stray line there would be read as a frame length.
pub fn serve_stdio() -> Result<()> {
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    // `read_frame`, not `read_frame_or_eof`: a oneshot child that never receives
    // a request is a client bug, and exiting 0 on it would tell the parent its
    // score "succeeded" with no bytes.
    let frame = proto::read_frame(&mut input)?;
    let req = proto::decode_request(&frame)?;
    let resp = answer(req);
    let body = proto::encode_response(&resp)?;
    proto::write_frame(&mut output, body.as_bytes())?;
    output.flush()?;
    Ok(())
}

/// One request in, one response out — the same dispatch the daemon's worker
/// uses, minus the queue (there is one caller and it is waiting on the pipe).
fn answer(req: Request) -> Response {
    match req {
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
        // Named, not silently ignored: this binary exists for one op, and a
        // caller that asks for another has a version or wiring bug.
        other => Response::error(
            format!("`egr-gpu --oneshot` answers Score only (got {other:?})"),
            "this is an internal protocol; the front end sends Score requests",
        ),
    }
}
