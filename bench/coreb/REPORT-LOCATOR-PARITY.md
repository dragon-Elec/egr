# `--locator` parity: the port reproduces both re-measured arms

The Python locator (`pyegr/locator.py`, ported from
`crates/egr-core/src/quick/locator.rs`) reproduces the oracle on the CoREB
120-query sample. `off` and `pick` are 120/120 per-query identical; `maxsim-rrf`
is **not re-measured** (see below).

Artifact: `results/locator_parity_v2603.json`, harness:
`locator_parity.py`, staging/selection imported from `quick_parity.py` (same
900-file tree, same 120 queries, `--k 10 --detail paths`).

## Results

| arm | port found@10 / top-1 | binary found@10 / top-1 | banked found@10 / top-1 | pairs (b/p) | identical |
|---|---|---|---|---|---|
| `off` | **112 / 64** | **112 / 64** | 103 / 64 | 40.0 / 40.0 | **120/120** |
| `pick` | **111 / 60** | **111 / 60** | 102 / 53 | 40.0 / 40.0 | 117/120* |
| `maxsim-rrf` | not re-measured | not re-measured | 102 / 61 | 30.0 banked (2.0x) | — |

\* The 3 non-identical queries differ only in ONE candidate's printed `cosine`,
in the 4th decimal. The cause is the wire, not the locator; see below. With the
one-line fix now in `_score_hs1`, all three reproduce exactly (verified by
re-running those 3 queries only; the 120-query arm was not re-run).

Every run pinned `--infer-runtime ort` on both sides: the banked table predates
the GPU-judge default, so pinning keeps the comparison about the locator rather
than a judge swap.

## The banked `off` baseline is from a different routing stage

The banked gate (`bench/locator-rust/coreb_gate.json`, binary at `2004cf4`) paid
**15 judge pairs on all 120 queries**. Today's binary pays **40**: the stage-1
union-width work shipped after that run (`8286a4a`..`c4405ff`, 2026-11-20) routes
NL queries to `static-depth 40 + union-cap 40` once the corpus clears
`2 * union_cap`.

So the banked `found@10` baseline moved +9 (103 → 112) and cannot be reproduced by
any `--locator` setting today. Deltas against that baseline do reproduce:
`pick` is 102 vs 103 banked and 111 vs 112 today — the same **−1**; top-1 is
64 → 60 today (**−4**) against 64 → 53 banked (**−11**). The arm still loses, and
`off` remains the default. `top-1` loss is smaller on the 40-candidate union, so
the banked −11 is a 15-candidate-union number.

`maxsim-rrf` was deliberately not run over 120 queries (daemon load was the
constraint). It is implemented and wired; on one dry-run query it paid 80 pairs
for 40 candidates (**2.0x**), and the banked CoREB run also paid exactly 2.0x
(29.975 mean, `judge_pairs = candidates + windowed`, every candidate windowed).
**The "1.36x pairs" quoted in `AGENTS.md` and `CLI.md` is the probe corpus's
379/1021 fraction, not CoREB's** — on this corpus the rrf arm costs 2x.

## `loc=509/136` is milliseconds, not window size

The per-query log prints `loc={timings_ms.locator binary}/{port}`. It is wall
time for the whole locator pass, table load included, measured by each front end
separately. `pick` means: binary 448 ms, port 138 ms — a speed difference, not a
window difference. The Rust path re-tokenizes every body twice (`best_window_text`
re-encodes) and computes the similarity matrix with a scalar 256-wide loop per
(token, token) pair; the port dequantizes rows with numpy and does one `Q @ D.T`.
The chosen windows are the same: 117/120 envelopes are byte-identical and the
other 3 move only a printed logit (below), with zero top-10 path differences.

## The 3 cosine diffs: an f32 printed through a decimal

The daemon writes each logit as Rust's shortest round-trip decimal for an f32.
The oracle renders that f32 with `{:.4}`; the port parsed the decimal as f64 and
rendered that. At an exact 5e-5 midpoint the two sides round apart:

| f32 (`Display`) | f32 at 4 dp | f64 from the wire at 4 dp |
|---|---|---|
| `-7.22615` | **-7.2262** | **-7.2261** |
| `4.54455` | **4.5445** | **4.5446** |
| `-8.25585` | **-8.2558** | **-8.2559** |

All three observed diffs are exactly these rows. `_score_hs1` now casts each
score to f32 on receipt, which is the same rule `wire.py` already states for
embedding components; the 3 queries then diff empty. This is generic to any
4-decimal rendering of a daemon score, not specific to `pick`; `off` simply had
no value on a midpoint in its 1,200 printed logits.

## Socket note for the next lane

The port cannot be handed a socket: it resolves `--socket`, then `EGR_SOCKET`,
then `$XDG_RUNTIME_DIR/egr/daemon.sock`, then `/tmp/egr-<uid>/`. A lane that
forgets `EGR_SOCKET` silently shares the user's daemon — this run's harness sets
it in the child env, but any ad-hoc `python3 -m pyegr` invocation does not.

## Reproduce

```bash
EGR_SOCKET=/tmp/opencode/loc/d.sock egr serve --socket /tmp/opencode/loc/d.sock --detach --idle 3600
EGR_SOCKET=/tmp/opencode/loc/d.sock python3 bench/coreb/locator_parity.py \
    --tree /tmp/opencode/coreb/tree --arms off,pick --out bench/coreb/results/locator_parity_v2603.json
```
