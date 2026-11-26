//! Client side of `egr serve` (SPEC §7.0): find or spawn the daemon and use it
//! as an `Embedder`.
//!
//! Split from one file that had grown past the 35 KB hard cap. The seam is
//! **what a vector is** versus **how the process is found**:
//!
//!   - [`embed`] — `RemoteEmbedder`, its `Embedder` impl, the round trip, and
//!     `embed_timeout` (the payload-scaled deadline).
//!   - [`lifecycle`] — `identity`, `connect_or_spawn`, `spawn`, `stop`,
//!     `status_json`, `disabled`, and the error classifiers.
//!   - `tests` — one module so the split did not change what is tested.
//!
//! The public surface is unchanged and re-exported below: `crate::remote::X`
//! resolves exactly as before, which is why `backend.rs`, `commands/` and the
//! integration tests needed no edit. Nothing was renamed and no behaviour moved
//! across the seam.

mod embed;
mod lifecycle;
mod oneshot;
mod score;

pub(crate) use embed::RemoteEmbedder;
pub(crate) use lifecycle::{
    DaemonInfo, StopAllOutcome, connect_or_spawn, disabled, identity, is_busy, is_timeout,
    scan_fleet, short, spawn, status_json, stop, stop_all,
};
/// The explicit-dir scan. Only tests need it today (they must never touch the
/// developer's real fleet), and an unused re-export is a build warning.
#[cfg(test)]
pub(crate) use lifecycle::scan_fleet_dirs;
pub(crate) use score::RemoteScorer;
/// The judge's last resort when no daemon answers: one request in a child
/// process (`egr-gpu --oneshot`), no daemon left behind.
pub(crate) use oneshot::OneshotScorer;

#[cfg(test)]
mod tests;
