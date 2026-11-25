# Dispatching a lane

Every subagent lane follows this. It exists because two things are silent when
wrong: the type feedback loop, and an uncommitted tree.

## 1. Worktree, always

```bash
cd /media/ray/data/maintainance/basic-RE/egr
git worktree add /media/ray/data/scratch/egr-<name> -b fix/<name>
```

One lane, one worktree, disjoint files. Never two lanes in one tree.

**Link the model weights in, file by file.** They are gitignored, so a worktree
gets only the tracked README and SHA256SUMS, and every test that needs an
artifact fails with a misleading "pre-existing" red. `ln -s <models>/<m> <wt>/models/<m>`
does not work either — the directory already exists, so the link lands *inside*
it as `<m>/<m>`. Link the files:

```bash
for m in f2llm80 embeddinggemma-2 hs-rerank-1 potion; do
  src=/media/ray/data/maintainance/basic-RE/egr/models/$m
  [ -d "$src" ] || continue
  mkdir -p "$WT/models/$m"
  for f in "$src"/*; do ln -sfn "$f" "$WT/models/$m/$(basename "$f")"; done
done
```

Measured 2026-11-25: three `test_index_dryrun_parity` cases failed in two worktrees
with `model_int8.onnx` missing, and passed once the files were linked.

## 2. Spawn with a throwaway prompt, then MOVE the session

The type loop follows the session root. A lane whose `pwd` is a worktree but whose
session is still rooted at the main checkout gets **no diagnostics at all** —
measured 2026-11-25: the identical five defects produced five diagnostics from a
main-rooted session and nothing from an unmoved worktree lane.

```
subagent(agent="fixer", model="<pinned>", prompt="Reply with exactly: ready")
opencode.session.move({ sessionID: "<child>", directory: "/media/ray/data/scratch/egr-<name>" })
subagent(sessionID="<child>", prompt="<the real brief>")
```

The move lands at the next safe boundary, so the throwaway first turn is not
waste — it is what makes the move apply before work starts.

Verify, once per lane:

- the lane reports `pwd` inside the worktree
- a probe write with one deliberate type error comes back with a diagnostic

Do **not** try to verify with `aft_inspect`: its header does not echo the root
path, and its file count can be identical to the main checkout's.

## 3. The brief has four non-negotiables

1. **No cargo, no CI, no build** while the port is in progress. The oracle is the
   already-built binary at `/media/ray/data/maintainance/basic-RE/egr/target/release/egr`.
2. **`ty check` before reporting**, from the lane itself. The loop's absence is
   silent, and a clean edit emits no status bar in a subagent.
3. **Commit as soon as tests pass**, then keep working. Two provider outages cost
   whole lanes today; untracked work in a worktree is one reboot from gone.
4. **Do not edit another lane's modules.** Name the owned files in the brief, and
   name the ones that belong to someone else.

## 4. Gates are parity, not prose

A ported layer is done when its output matches the oracle: byte-identical bodies,
identical ranking, identical exit codes. Commit a golden fixture generated from
the binary so the suite runs without it, plus a live test gated on `$EGR_BIN`.

Report format: commits, the parity table with counts, the raw diff if any, and
anything unachieved with the measured reason. A summary is not evidence; the
orchestrator re-runs the gate before merging.

## 5. Merging

Merge with `--no-ff`, then re-run the full suite and `ty check` on master. A
merge that changes counts is a finding, not a formality.
