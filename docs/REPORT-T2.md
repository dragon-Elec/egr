# REPORT — T2: `set_var` without the test lock

2026-11-24. Task text: `docs/DISPATCH.md` §3 T2. Acceptance: every test that
reads or writes the env variables takes the guard for the whole dependent body;
the suite passes 5 consecutive times.

## 1. What changed

| commit | change |
|---|---|
| `689eacd` | `src/testlock.rs` is now a **read/write** lock: `env()` (writer, exclusive) and `env_shared()` (reader); 15 previously unguarded tests take the reader. |
| `290eac0` | `freshness::tests::same_size_and_second_reads_fresh_even_if_content_changed` waits for a second boundary first — it is a same-second test on whole-second mtimes and failed once for exactly that reason. |
| (this file) | `AGENTS.md`'s stale "still call `set_var` bare" note replaced with the real rule. |

## 2. The premise, checked

DISPATCH named `src/quick/tests.rs` and `src/quick/locator_wiring_tests.rs` as
calling `set_var` bare. Half right:

- **`grep -rn 'set_var("EGR_' src/` finds 34 sites in 13 files, and every test
  that contains one already held `testlock::env()`.** Nothing to add there.
- **`src/quick/locator_wiring_tests.rs` has zero `set_var` calls.** Its five
  tests are *readers*: they drive `quick::run`, which reads `EGR_EMBEDDER`,
  `EGR_JUDGE`, `EGR_CHUNK_MAX_CHARS`/`EGR_CHUNK_OVERLAP_LINES` (via
  `ceremony`/`chunker`) and `EGR_QUERY_TASK`/`EGR_DOC_TITLE`. A concurrent
  writer in another test flips their inputs, which is the same failure the
  DISPATCH described — the bug was the *reader* side, and it was 15 tests wide,
  not the writer side. The repo's own rule already said so: "tests that only
  read the environment through the code under test take it too, because 'read'
  is a dependency on the writer."

Found by scanning every `#[test]` body for a call into env-dependent code
(`retain_tree(`, `opts_for(`/`run(&`, `worker(`, `run(rx`) with no guard:

| file | tests |
|---|---|
| `src/quick/tests.rs` | 6 (`slice_line_numbers_match_source`, `all_binary_tree_refuses_with_named_counts`, `budget_gate_refuses_oversize_tree_with_three_hints`, `refusal_happens_before_any_body_is_retained`, `max_bytes_guard_fires_independently_of_budget`, `quick_writes_nothing_into_the_target_tree`) |
| `src/quick/locator_wiring_tests.rs` | 5 (all of them) |
| `src/daemon/worker.rs` | 4 (the worker tests that do not set `EGR_TEST_ORPHAN_CHECK_MS` themselves, but call `orphan_check_every()`) |
| | **15** |

Four candidates the scan flagged were refuted on reading: `freshness.rs`
`cache_is_consistent_within_a_run`, `store/tests.rs` `line_end_is_emitted`,
`commands/cli_tests.rs` `empty_query_is_rejected_before_store_access` and
`search.rs` `rrf_zero_vector_weight_ranks_lexical_only` reach no env-reading
code (they passed `Store::open` an explicit model id or assert on a pure
function). No guard added, deliberately.

## 3. The measurement that shaped the fix

Guarding the 15 with the existing mutex is correct and doubles the suite:

| configuration | `cargo test --release` wall | note |
|---|---|---|
| before (baseline at HEAD) | **50 s** (50.2 / 50.1, two runs, `2f5dc8d`) | 15 tests run parallel to the guarded set |
| all 15 take `testlock::env()` (mutex) | **101.7 s** (101.66 / 101.65, two runs) | reproducible; `user 16 s` — it is waiting, not working |
| readers take `env_shared()` (RwLock) | **68.7 s** | final shape, 4 of 5 acceptance runs at 72 s wall including integration |

Cause of the 101 s: the five `locator_wiring_tests` drive `quick::run` over the
probe corpus with the real hs1 scorer, and they are not cheap —
`pick_moves_the_fixture_queries_as_banked` **18.7 s**,
`maxsim_rrf_pair_count_follows_the_windowed_fraction` **5.7 s** (measured with
`/usr/bin/time` on the test binary, one test per process). Under an exclusive
lock those ~30 s sit on the critical path, blocking every other guarded test.

A reader only needs to exclude *writers*: two readers cannot corrupt each other,
and no writer can run while either is inside its env-dependent body. That is
exactly `RwLock`, so `testlock` now exposes `env()` (write) and `env_shared()`
(read). The 68.7 s is the residual cost of the dependency being real — the
readers now share with each other, but still cannot overlap a writer, and the
writer set is the daemon/backend/text-encoding tests.

## 4. The flake that the acceptance run caught

`freshness::tests::same_size_and_second_reads_fresh_even_if_content_changed`
failed on acceptance run 1 of 5:

```
left: Changed
right: Fresh
  at src/freshness.rs:333
```

Not caused by the guard work — it is a same-second test on a whole-second mtime
(`freshness.rs` rule 1 stores `as_secs()`), and its two writes straddled a
boundary. Rate observed: **1 failure in 4 loaded full-suite runs** (the suite is
263 tests over 12 threads on 6 cores, 68 s). Fixed by starting the test just
past a second boundary (~990 ms of window instead of "whatever is left of this
second"); the asserted property is unchanged and the test now takes 0.96 s.

## 5. Suite

Five consecutive full runs after both commits, `--release`, under
`bench/tools/sentinel.py` (no `--ceiling-ram` override), `ORT_DYLIB_PATH` unset:

| run | bin | integration | warnings | wall |
|---|---|---|---|---|
| 1 | 263 passed / 0 failed / 3 ignored | 34 passed | 0 | 98 s |
| 2 | 263 / 0 / 3 | 34 | 0 | 72 s |
| 3 | 263 / 0 / 3 | 34 | 0 | 72 s |
| 4 | 263 / 0 / 3 | 34 | 0 | 72 s |
| 5 | 263 / 0 / 3 | 34 | 0 | 72 s |

263 = the DISPATCH's 258 baseline plus the 5 `egr verify` unit tests landed
earlier today. Integration totals are the seven binaries
(2+2+4+10+13+3 = 34). No sentinel kill, no breach message in these five runs.

## 6. What I could not do

- **Prove the races were real.** The guards close a dependency; they do not
  reproduce a failure. The earlier lanes' parallel-run failures on untouched
  tests were never captured with a log, and 5 consecutive runs on this box do
  not reproduce them either. What can be stated is the mechanism (a writer
  inside another test's read window) and that it is now impossible by
  construction. A settling experiment would be a stress harness that runs the
  binary's test suite 20× with a deliberate `set_var` writer loop — not run, and
  not worth its 25 minutes here.
- **Get the suite back to the pre-guard 50 s.** The remaining 18 s is real
  serialization, not overhead: the locator tests must not see a concurrent
  write. The only way to remove it is to stop them depending on process env
  (thread the embedder/judge/chunker knobs into `QuickOptions` instead of
  reading `std::env` in `quick::run`). That is a code change to the shipped
  path for test speed, so it is reported, not done.
