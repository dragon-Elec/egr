# egr — round 7: verification of `cf92505` (spec r6) + `66b5878` (m2 deps)

Reviewer: Saffron · 2026-11-09
Subject: `cf92505` ("spec(r6): V1-V4") and `66b5878` ("feat(m2): ort+tokenizers deps")
Method: diff read + build/test + artifact inspection of the downloaded model + symbol-level
verification of the "verified live" claim.

Companion to `REVIEW.md` (r1) … `REVIEW-r6.md` (r6).

---

## Scoreboard

| Item | Claim | Verdict |
|---|---|---|
| V1 | §12.3 names the real writers | **FIXED** — verified, and better than asked |
| V2 | §12.4 row-order question replaced | **FIXED** — verified, with the right warning |
| V3 | §6 "4k" wording precise | **FIXED** — verified |
| V4 | §9.7 FTS5 error wording accurate | **FIXED** — verified |
| m2-a | ort statically linked, verified live | **TRUE FOR THE PROBE, NOT FOR egr** — see W1 |
| m2-b | gemma-2 q8 artifacts downloaded | **TRUE, but the wrong export** — see W2 |
| m2-c | shas to verify in harness step | **NOT DONE** — see W3 |

Build: clean, zero warnings. Tests: 13 pass. Binary: 23 MB debug, 3.5 MB release.

---

## Spec V1–V4: all four landed, and V1/V2 are better than requested

**V1** — §12.3 now names `rebuild_vectors_streaming` (index) and `rebuild_vectors_from_db`
(drop), and adds the note that `write_vectors` survives only for the empty `drop --all` case.
That is exactly right and more precise than my suggestion.

**V2** — §12.4 replaced with the EGR2 invariant, and it includes the sentence I most wanted:
"There is deliberately **no** row-order invariant — the map exists precisely so deletions can
leave gaps; do not 'fix' the code to restore density." That is the guardrail that prevents a
future contributor from reintroducing B2. Good.

**V3** — §6 now says "top 4k candidates (4 × the requested k, not a fixed 4000 — the multiplier
scales with the request)". Unambiguous.

**V4** — §9.7 now says errors propagate with exit 1 and full cause chain but surface raw SQLite
text. Accurate; I verified both `(((` and `AND` exit 1.

The spec is now a contract that matches the code. This closes the item I raised in r3, r4, r5 and
r6. Milestone 1 is audited clean.

---

## Milestone 2 findings

### W1. `ort` and `tokenizers` are declared in egr's Cargo.toml but not used by egr

The commit says "verified with standalone probe: env init ok, session builder ok, OrtGetApiBase×2
in nm, 30MB binary". All of that is true — **of the probe**, which lives at
`/tmp/opencode/ort-probe`, outside this repository.

egr itself does not reference them:

```
$ grep -rn "ort::\|tokenizers\|use ort\|onnx" src/
(no matches)

$ nm target/debug/egr | grep -c OrtGetApiBase
0

$ strings target/debug/egr | grep -ci onnxruntime
0
```

`ldd` shows only libc/libm/libgcc — no ORT. The 23 MB debug binary is the same size it was before
the deps were added. So the dependency is resolved in `Cargo.lock` and compiled into
`target/debug/deps`, but dead-code elimination drops it entirely because nothing references it.

This is not a bug — it is the correct state for "deps added, backend not written yet". But the
commit message reads as if egr now links ORT, and it does not. Worth being precise about in the
next commit message, because "verified live" is the kind of claim a reviewer will take at face
value (I nearly did).

The real risk is the one I flagged in r5 and r6 as R7: **`build_embedder()` must land in the same
commit as the backend.** Right now `StubEmbedder::new(STUB_DIM)` is still constructed inline at
four call sites, and the index on disk was built by `stub-256`. The moment an ONNX backend exists,
`search` will need to construct it — and if the four call sites still say `StubEmbedder`, every
query will hit the model-swap gate. That refactor is now the gating item for milestone 2, not a
nice-to-have.

### W2. The downloaded artifact is the multimodal export, not "text component only"

Spec §5: "Model: EmbeddingGemma-2, **text component only**, ONNX int8 (group-wise quantized)
export".

What is actually in `models/embeddinggemma-2/`:

```
model_quantized.onnx        484 KB    (graph)
model_quantized.onnx_data   299 MiB   (weights, = 314 MB decimal — size claim correct)
tokenizer.json               30 MiB
config.json                          (architectures: ["EmbeddingGemma2Model"])
```

The graph contains **143 `multimodal_merge` nodes** and declares `audio_features` and
`image_features` as graph inputs alongside `input_ids` and `attention_mask`:

```
0/model/multimodal_merge/audio_features/Add_count
0/model/multimodal_merge/image_features/Add_count
...
audio_features
image_features
input_ids
attention_mask
```

`config.json` also carries `audio_config` (hidden_size 1024, 12 layers) and `vision_config`
(hidden_size 768, 16 layers).

So this is the **full multimodal** export from `onnx-community/embeddinggemma-2-ONNX`. The spec
says text-only. Three consequences:

1. **You are shipping 300 MB of weights you will never use.** The audio and vision towers are in
   the file. For a tool whose §1.3 design target is an 8 GB DDR3 laptop, that is real download and
   disk cost for zero function.
2. **The graph may not run with text-only inputs.** If `audio_features` and `image_features` are
   required inputs, `session.run` will error unless you feed empty tensors. That is a harness
   problem you will hit in the next step, and it is better to know now.
3. **The spec's "text component only" is now false** in the same way §3 was false for three
   rounds. Either find the text-only export (onnx-community publishes several variants) or change
   §5 to say multimodal-with-unused-towers and note the size cost.

Verify before writing the harness: run `session.inputs()` and see whether the audio/image inputs
are mandatory or optional. If mandatory, either feed zero-length tensors or switch artifacts.

### W3. The shas were not recorded

The commit says "shas to verify in the harness step". `dl-list.txt` records the five URLs but no
checksums. This matters more than usual here:

- The file is 300 MB from a third-party HF repo. A corrupted or substituted download is not
  detectable by size alone.
- The spec's entire fidelity argument (0.9997 cosine) rests on this being the specific artifact
  the third party measured. A different quantization of the same model would silently invalidate
  that number.

Record the sha256 of each of the five files in `dl-list.txt` (or a sibling `SHA256SUMS`) as part
of the download step, and have the harness verify before loading. Cheap, and it makes the
"third-party-measured" claim auditable.

### W4. `models/` is gitignored — correct — but nothing pins the model version

`.gitignore` gained `models/`, which is right (300 MB of weights do not belong in git). But that
means the model is now an unversioned external dependency with no lockfile. Two developers running
`egr index` with a real embedder could load different artifacts and produce incompatible indexes
— and the model-swap gate keys on `model_id`, which is a string the code chooses, not a hash of
the weights.

Suggest: `model_id` should incorporate the artifact hash (e.g. `gemma-2-q8:<sha256-prefix>`), so
two different downloads of "the same" model cannot silently mix vectors. That is the same class of
protection EGR2's in-file rowid map provides for rowids, applied to model identity. It also makes
§2.4's "model swap is a hard gate" actually enforceable rather than dependent on a hand-written
string.

### W5. AVX2 requirement contradicts the stated hardware target

The commit notes: "pyke prebuilts require AVX2 — fine on the 12400F, the i3 target needs a
custom-ORT or CPU-compat check before port".

§1.3 names the design target as "2-core CPU, 8GB DDR3". An i3 of DDR3 vintage (Sandy/Ivy Bridge,
2011–2013) does not have AVX2 — that arrived with Haswell in 2013. So the prebuilt ORT binary
will **SIGILL** on the stated target hardware.

This is a genuine spec-vs-implementation conflict, and it is the kind that only shows up on the
user's machine. Options:

1. Build ORT from source with `--minimal` and no AVX2 (slow, but portable).
2. Ship two binaries and detect at runtime.
3. Change §1.3's target to "AVX2-capable CPU" and accept that DDR3-era machines are out.

I would do (3) and say so plainly in the spec, because (1) and (2) are a lot of build complexity
for a v1. But it must be a conscious decision, not a footnote in a commit message. Right now §1.3
promises hardware the chosen runtime cannot run on.

---

## Carried forward

- **R7 → now gating**: `build_embedder()` before the backend lands. Four inline `StubEmbedder`
  call sites will break the moment a real model exists.
- **S9 / §9.9**: EGR2 `open` does not assert rowid uniqueness/ascending/>0. Correctly listed.
- **§9.8**: whole-chunk size cap. Milestone 2.
- **U4**: git history still holds the 304 `/tmp/opencode` paths in `606fe3b`. Scrub before
  publishing.

---

## Priority

1. **W2** — confirm whether the multimodal graph runs on text-only inputs, or switch to the
   text-only export. This blocks the harness.
2. **W3** — record sha256 for the five artifacts. Cheap, and it makes the fidelity claim auditable.
3. **R7** — `build_embedder()`, in the same commit as the backend.
4. **W5** — decide the AVX2 question and put the answer in §1.3.
5. **W4** — hash the model into `model_id`.
6. **W1** — just be precise in the next commit message: the probe links ORT, egr does not yet.

---

## The honest summary

The spec work is done and done well. V1 and V2 are better than what I asked for — §12.4's "do not
fix the code to restore density" is exactly the guardrail that keeps B2 from coming back. The spec
now matches the code, and milestone 1 is audited clean after seven rounds.

Milestone 2 has started with a real, working ORT link — in a probe, not in egr. That is a
reasonable first step, but the commit message overstates it, and the artifact that was downloaded
is the multimodal export while the spec says text-only. Neither is fatal; both are the kind of
thing that costs a day later if not caught now. The AVX2 note is the one I would escalate: it
means the prebuilt runtime cannot run on the hardware §1.3 names, and that needs a decision rather
than a footnote.
