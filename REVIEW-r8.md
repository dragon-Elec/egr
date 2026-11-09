# egr — round 8: verification of `0a18def`, `326a5ca`, `b803459`

Reviewer: Saffron · 2026-11-09
Subject: r7 fixes + the real gemma-2 backend
Method: full read of `src/embedder.rs` (559 lines), build/test, live end-to-end runs against the
real 300 MB model, and adversarial probes on the artifact-verification and batching paths.

Companion to `REVIEW.md` (r1) … `REVIEW-r7.md` (r7).

---

## Scoreboard

| Item | Claim | Verdict |
|---|---|---|
| R7 | `build_embedder()`, backend + call sites in one commit | **FIXED** — verified, all four sites |
| W1 | ORT actually linked in egr | **FIXED** — 2 symbols, 107 MB debug binary |
| W2 | multimodal artifact accepted with evidence | **ACCEPTED** — works, but see X5 |
| W3 | SHA256SUMS pinned and verified | **FIXED, with two bugs** — see X1, X2 |
| W4 | `model_id` keyed on artifact hash | **FIXED, misnamed** — see X3 |
| W5 | AVX2 floor stated | **FIXED** in spec |
| — | semantic retrieval actually works | **YES** — verified, this is the milestone gate |

Build: clean, zero warnings. Tests: 14 pass, 1 ignored (gemma, artifact-gated). The ignored test
**passes when run**: `cargo test gemma_backend_end_to_end -- --ignored` → ok in 3.81s.

---

## The milestone 2 gate is met

This is the thing that matters most, so it goes first. Real semantic retrieval, zero lexical
overlap, correct ranking:

```
corpus: auth.rs (oauth code exchange), groceries.txt (eggs milk chocolate), deploy.sh (kubectl rollout)

$ egr search "how do users log in"
 1. auth.rs        <- no "login", no "user" in the file
 2. groceries.txt
 3. deploy.sh

$ egr search "shopping list for breakfast"
 1. groceries.txt  <- no "shopping", no "breakfast"

$ egr search "roll out new version to production"
 1. deploy.sh      <- no "version", no "production"
```

All three rank the semantically correct file first with no token overlap. That is the property the
stub could never provide, and it is the whole point of milestone 2. The index carries
`model=gemma-2-q8:3b3a3ea64a88b94b`, dim 256, and the vectors are real.

Also verified:

- **Rebuild byte-identity with ceremony.** Index, copy `vectors.bin`, `--force` rebuild, `cmp`:
  identical. The `chunk_input` ceremony is applied in both streaming passes, which was the risk
  when adding a path-dependent transform to a two-pass rebuild. It holds.
- **Model swap gate.** `EGR_EMBEDDER=stub` against a gemma index hard-errors with the rebuild
  instruction; `index --force` swaps cleanly. §2.4 works and now keys on a real artifact hash.
- **Batch splitting preserves alignment.** Two 3000-word files plus a short one: the
  attention-budget splitter fires (15.6 s for 3 chunks, so it is splitting), and each query still
  hits its own file. Order and count survive the split. This was the highest-risk code in the
  commit and it is correct.
- **`query_input` is actually wired.** `main.rs:288` calls `emb.query_input(query)` before
  embedding, so the query ceremony is not dead code.

---

## New findings

### X1. SHA256SUMS verification hashes every file with blake3, discards it, then shells out to `sha256sum`

`verify_sha256sums` (embedder.rs:471–502) reads each artifact into a `blake3::Hasher` in a 1 MB
loop — then never uses the result. It then runs `std::process::Command::new("sha256sum")` on the
same file, spawning an external process that reads the file **again** from disk.

So every artifact is read twice, and 313 MB of blake3 work is thrown away:

```rust
let mut hasher = blake3::Hasher::new();
loop { ... hasher.update(&buf[..n]); }   // <-- result never read
...
let got = std::process::Command::new("sha256sum").arg(&path).output()?;
```

There is also dead scaffolding around it:

```rust
let tool = std::path::Path::new("/usr/bin/sha256sum").join("");
let _ = tool;                             // <-- pure noise
```

Fix: delete the blake3 block and the `tool` lines. If you want to avoid the subprocess, add `sha2`
as a dependency (it is ~40 KB and already in the tree transitively via `tokenizers`); otherwise
keep the subprocess and drop the wasted hashing. Either way, one file read, one hash.

### X2. Checksum verification requires files it explicitly skips

The comment says the fp32 reference pair is "reference material" and the code `continue`s past
them without verifying. But the existence check runs **before** the skip:

```rust
let path = dir.join(name);
if !path.is_file() {
    anyhow::bail!("{} listed in SHA256SUMS is missing", path.display());   // <-- runs first
}
if matches!(name, "model.onnx" | "model.onnx_data") {
    continue; // reference-only artifacts
}
```

Reproduced: deleted `model.onnx` and `model.onnx_data` (1.08 GB of fp32 reference weights egr
never loads), kept the q8 pair and the tokenizer:

```
$ EGR_MODEL_DIR=$T egr index .
Error: /tmp/.../model.onnx listed in SHA256SUMS is missing
```

The model cannot open. So egr **requires** 1.08 GB of files it will never read, because they are
listed in the sums file. Anyone who downloads only the q8 artifacts — the sensible thing, and what
`dl-list.txt` actually lists — cannot start the backend.

Fix: move the `matches!` skip above the `is_file()` check, or better, split the sums file into
`SHA256SUMS` (load-bearing: q8 + tokenizer + configs) and `SHA256SUMS.reference` (fp32 pair,
verified-if-present). The current state is a hard dependency on dead weight.

### X3. `file_sha256_hex_prefix` is named sha256 and computes blake3

```rust
fn file_sha256_hex_prefix(path: &Path, hex_chars: usize) -> Result<String> {
    let mut hasher = blake3::Hasher::new();   // not sha256
    ...
}
```

The comment acknowledges it ("blake3 is not sha256… HEX_PREFIX carries file identity the same
way"). That is true — blake3 is a fine identity hash — but the function name says sha256, and
`model_id` renders the result as `gemma-2-q8:3b3a3ea64a88b94b`, which a reader will reasonably
assume is a sha256 prefix. It is not. Rename to `file_identity_hex_prefix` (or `file_blake3_...`)
and say so in the model_id doc. Small, but this is exactly the class of mislabeling that cost
three rounds on §3.

### X4. `status` and `drop` load a 300 MB model to print counts

`cmd_status` (main.rs:398) and `cmd_drop` (main.rs:431) both call `build_embedder()`. For `status`
that means: verify 313 MB of checksums, load a 313 MB ONNX session, and initialize ORT — to print
`chunks: 3 across 3 paths`.

Measured: `egr status` takes **3.4 s** on a one-file index. `egr index` takes 3.8 s. `egr search`
takes 3.7 s. So `status` costs as much as a real query.

`status` needs `model_id` and `dim` for the swap-gate display — but both are already in the DB
`meta` table. Read them from there; no model required. `drop` genuinely needs the embedder only
for `--all` (to write an empty vector file, which needs nothing but `dim`).

This is the §2.1 "no daemon, predictable resource behavior" constraint applied to the CLI surface:
a status command that loads a 300 MB model is the opposite of predictable. Fix: `Store::open`
already reads `meta`; expose `stored_model_id()` / `stored_dim()` and have `status`/`drop` use
those, constructing a real embedder only where inference actually happens.

### X5. The multimodal artifact is accepted, but the spec still says "text component only"

r7's W2 was answered with evidence: the multimodal graph runs text-only when fed zero-length
`[0,512]` tensors for `image_features`, `video_features`, `audio_features`, which are mandatory
inputs. That is a legitimate resolution and the code handles it correctly.

But §5 still reads "EmbeddingGemma-2, **text component only**". The commit message says "accepted
with evidence", which is fine for the commit, but the spec is the contract and it now describes a
model that was not shipped. Two options:

1. Update §5: "multimodal export, text path only; audio/vision towers are present in the artifact
   and fed zero-length tensors (mandatory graph inputs). Costs ~300 MB of unused weights."
2. Find and switch to a text-only export.

I would do (1) and note the size cost, because the evidence is good and the runtime works. But the
spec must say what is true — that is the lesson of §3/EGR1, which took four rounds.

### X6. `model_id` hashes only `model_quantized.onnx_data`, not the tokenizer

`model_id = gemma-2-q8:<blake3-prefix of onnx_data>`. The weights are pinned; the tokenizer is not.
Two different `tokenizer.json` files with identical weights produce the same `model_id` and
therefore can be mixed in one index — with different tokenization, so different vectors for the
same text.

Low probability (the tokenizer ships with the model), but the whole point of W4 was "two different
downloads of the same model can never mix vectors". Fold the tokenizer hash into the id:
`gemma-2-q8:<weights8>:<tok8>`. Cheap, and it closes the stated invariant.

---

## Carried forward

- **S9 / §9.9** — EGR2 `open` does not assert rowid uniqueness/ascending/>0. Still open, still
  listed.
- **§9.8** — whole-chunk size cap. Now more relevant: `GEMMA_MAX_TOKENS = 2048` truncates silently,
  so an oversized chunk loses its tail without any signal. Worth a telemetry count of truncated
  chunks.
- **U4** — git history still holds the 304 `/tmp/opencode` paths in `606fe3b`.
- **§10 probe harness** — the milestone 2 gate in the spec is "beat the stub by ≥15 recall@10
  points on the semantic half". I verified three hand-picked semantic queries work; the formal
  40-query harness with a recall number has not been run. That is the remaining gate item.

---

## Priority

1. **X2** — the model cannot open without 1.08 GB of unused fp32 files. This will bite the first
   person who downloads only the q8 artifacts, which is what `dl-list.txt` tells them to do.
2. **X4** — `status` should not load a 300 MB model. 3.4 s to print a chunk count.
3. **X1** — double file read + discarded blake3 + dead `tool` lines in the verify path.
4. **X5** — update §5 to describe the multimodal artifact honestly.
5. **X3, X6** — rename the hash function; fold the tokenizer into `model_id`.
6. **§10 harness** — run the 40-query recall measurement. That is the actual milestone gate.

---

## The honest summary

The backend is real and it works. Semantic retrieval with zero token overlap, correct ranking,
byte-identical rebuilds with ceremony, a working swap gate keyed on an artifact hash, and a batch
splitter that preserves alignment under attention-memory pressure. R7's gating condition was met
exactly as asked — backend, `build_embedder`, and call-site consolidation in one commit. That is
the cleanest piece of work in the series.

The bugs that remain are all in the artifact-verification layer, which is the newest and least
exercised code. X2 is the one that will actually stop a user: the model refuses to open unless you
also have 1.08 GB of fp32 reference weights that egr never reads, because the existence check runs
before the skip. X4 is the one that will annoy them: `status` takes as long as a query because it
loads the model to read two values that are already in SQLite.

Neither is architectural. Both are a few lines. But X2 in particular turns a working backend into a
non-starting one for anyone who follows the download list, so I would fix it before anything else.
