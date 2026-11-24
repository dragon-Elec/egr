# REPORT — T1: warm the daemon at start

2026-11-24. Task text: `docs/DISPATCH.md` §3 T1. Acceptance: three daemon
restarts, first real `quick` call under **600 ms** of judge time; warm unchanged;
ranking unchanged; one stderr line.

**Outcome: shipped, but the 600 ms bar is MISSED — 2,066 ms on Vulkan and
1,567 ms on ort. The measurement that explains why is in §4, and it is not a
tuning miss.**

## 1. What changed

| commit | change |
|---|---|
| `11ba932` | `RemoteScorer::open` uses `backend::socket_override` instead of `resolve(None)` — the judge's daemon client ignored `EGR_SOCKET` and started a second daemon on the default path (found while measuring this task; see §5). |
| `087a8c8` | `serve` warms: load the scorer and run one forward at the shipped 40-pair width **before** the socket answers `ping`; `--no-warm` opt-out; one stderr line per skip; the client-driven auto-spawn passes `--no-warm`; `--detach` waits `READY_TIMEOUT_WARM` (30 s) instead of 5 s. |

Warming is skipped, with a named reason, when: `--no-warm`; the resolved default
embedder is the stub (`EGR_EMBEDDER=stub` — every integration daemon); the
configured judge is `--judge embedder`; or hs1's artifacts are not usable.
`embedder::resolved_spec` was added so that decision sees `EGR_EMBEDDER` exactly
as `build_embedder` does (the registry auto-pick alone does not, which is how the
first cut warmed hs1 inside the fleet tests).

## 2. The measurement — 3 restarts per arm, `src`, k=3, 40 pairs

`/tmp/opencode/t1_measure.sh`: one fresh daemon per arm on its own socket, wait
for its own `serve: ready` line, then run `quick` four times on that daemon.

### ort (default build)

| arm | ready | 1st call judge | 2nd call judge |
|---|---|---|---|
| `--no-warm` | 82 / 82 / 86 ms | 2,574 / 2,533 / 2,487 | 1,607 / 1,536 / 1,577 |
| warm (default) | 2,238 / 2,203 / 2,180 ms | **1,550 / 1,547 / 1,605** | 1,562 / 1,627 / 1,613 |

Load 802-815 ms, warm forward 1,308-1,375 ms in the daemon's own log line.

### burn-Vulkan (`--features burn-vulkan-full`, `EGR_BURN_DEVICE=vulkan`)

| arm | ready | 1st call judge | 2nd call judge |
|---|---|---|---|
| `--no-warm` | 82 / 84 / 85 ms | 3,292 / 3,302 / 3,272 | 289 / 288 / 284 |
| warm (default) | 3,216 / 2,122 / 2,122 ms | **2,086 / 2,046 / 2,067** | 283 / 281 / 289 |

Load 991-2,055 ms, warm forward 1,044-1,068 ms. Ranking was byte-identical
between arms (same `results` array, same `cosine` values) — warming changes when
the model runs, not what it answers.

**Read it this way:** warming removes the model load from the first query and
pays the pipeline's first forward at startup instead. First-call judge drops by
**966 ms (38%) on ort** and **1,203 ms (37%) on Vulkan**; steady state is
unchanged to within noise, which is the "warm unchanged" half of the acceptance.

## 3. What the daemon pays for it, and why auto-spawn refuses it

- Startup before `ping`: **2.2 s** on ort, **2.1-3.2 s** on Vulkan (two runs at
  2.1 s, one at 3.2 s with the GPU busy).
- Memory: the scorer stays resident (ort ~530 MB RSS, Vulkan ~455 MB VRAM).
- The client-driven auto-spawn has a **5 s** readiness budget and kills the child
  it cannot reach. Asking for a warmed child there would time the spawn out and
  fall back in-process — strictly worse than the cold query it meant to speed
  up. So `remote::spawn(socket, idle, warm)` spells `--no-warm` for the
  client path, and `--detach` — an explicit "have a daemon ready" — is the arm
  that warms and waits.

Verified: `EGR_SOCKET=… quick` with no daemon spawns
`serve --socket … --idle 300 --no-warm` (cmdline checked), ready in ~80 ms, and
that first query pays 3,330 ms of daemon judge, exactly as before this change.

## 4. Why the 600 ms bar is not reachable this way

burn specialises its kernels **per (batch, sequence) shape**, and the synthetic
warm reproduces exactly one shape. After a 40-pair warm at 110-word bodies:

| first real call after the warm | judge |
|---|---|
| same query, same 110-word slices | 2,037 ms |
| same query, `--rerank-slice-words 40` | 304 ms, then 134 ms |
| different query, `probe/corpus` (25 pairs) | 1,209 ms |
| any repeat of a shape already seen | 120-289 ms |

So each unseen shape costs 1.2-1.8 s of its own, and which shapes a query hits
depends on its candidate lengths and the attention budget split — unknowable at
startup. To meet 600 ms one would have to warm the shape the next query will
use. Warming N shapes costs N × ~1.7 s of startup, on top of the load.

Also worth recording: the dispatch's "1.2-1.6 s first forward" did not reproduce
as a constant. Measured first-forward in the warm step: 1,030-1,070 ms in five
of six runs, **5,024 ms** in one (GPU contended — a 178 MB `opencode`/desktop
load was present). A first-forward number on this box needs the GPU state beside
it.

## 5. The defect found on the way

`RemoteScorer::open` did `daemon::socket::resolve(None)`. With a warmed daemon on
`EGR_SOCKET=/tmp/opencode/probe.sock`, `quick`'s judge connected to the DEFAULT
socket instead: the named daemon reported `requests_served: 0` while a second
daemon (spawned by the client) served the 40 pairs — two daemons and two copies
of the models for one query. Fixed in `11ba932`; `status --json` on the named
socket now shows the served count rising.

## 6. Suite

`cargo test --release` under `bench/tools/sentinel.py`, `ORT_DYLIB_PATH` unset:
**263 passed / 0 failed / 3 ignored** (bin) + **34** (integration), **0
warnings**, 68.5 s. One failure was caught and fixed during the work: the fleet
test's stub daemons had warmed hs1 (see §1), which `fleet_lists_and_stops_two`
detected as two unexpected residents.

## 7. What I could not do

- **Meet <600 ms on the first real call.** §4 is the evidence: 2,037 ms (ort:
  1,550 ms, which is simply ort's steady state — 1,299 ms on the shipped 28-pair
  shape is the same number). What would settle whether *any* design can: an
  experiment that warms the exact shape a query will use, i.e. warming inside
  `quick` before the timed region, which is measuring the client, not the daemon.
- **Warm without delaying readiness.** The worker owns the resident table, so a
  background warm would be a change to `daemon/worker.rs` (35,658 B, near the
  35,840 B cap) plus a queue-peek so a client that is already waiting is served
  first. That is the alternative I would build next: it would let `--detach`
  answer in ~80 ms and still be warm when the user's first query arrives, at the
  cost of not helping a query that arrives inside the warm window.
- **Pre-load the judge and skip the forward** as a cheaper arm: not measured
  separately. The forward is what covers pipeline init, and the load is the
  800-2,055 ms half; the table in §2 gives both, so the arm can be derived but
  was not run.
