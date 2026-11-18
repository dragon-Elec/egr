# gemma2 burn port — gates and fixtures

Two gates, both run through `egr --check-burn` on a `--features burn-rt` build.

## `gemma-vs-port` — THE gate (port correctness)

Compares egr's `src/infer/gemma2_rt.rs` against reference vectors from the
verified probe, at **full 768 dims** (before the MRL slice) so the slice cannot
mask a decoder bug. Exits 1 below `numerics::GATE_MIN_COSINE` (0.999).

### Fixture contract — `ref-768.json`

```json
{"texts": ["exact line 1 that was piped in", "line 2", "..."],
 "embeddings": [[0.01, ... 768 floats ...], ["..."]}
```

`texts` is the contract, not `ids`: the probe's `embed` mode emits only
`{"seq":N,"embeddings":[...]}` — it has no id array — so the gate tokenizes
these same strings in-test with the same `tokenizer.json`.

### How the reference is generated (must be reproduced exactly)

The probe runs, per text:

* the model's own `models/embeddinggemma-2/tokenizer.json`;
* `encode(text, true)` — `add_special_tokens` ON;
* **no ceremony prefix, no truncation** (the model's own length policy);
* one text per forward, at its natural length, all-false pad mask — the probe
  never pads, because padding perturbs the result through the mask.

The gate mirrors those four things. It deliberately does NOT apply
`ceremony::Kind::Gemma`: the reference has no task/title prefix, so decorating
would make the cosine legitimately wrong and send the next reader hunting a
phantom decoder bug. The shipped-ceremony comparison is `gemma-vs-ort`'s job.

Generation (after all rustc processes are gone — never during a build):

```bash
cd /media/ray/data/scratch/gemma-burn
free -m   # ≥ 2500 MB available before a model load
printf '%s\n' 'def add(a, b):' '    return a + b' ... | \
  ./target/release/gemma-burn-probe-vulkan embed --device vulkan /tmp/raw.json
```

Then wrap into the fixture shape above, preserving the exact `texts` order.

## `gemma-vs-ort` — informational (runtime delta)

burn (f32 safetensors) vs the shipped q8 ONNX, both at the registry's declared
MRL width (256). The q8 artifact is lossy against f32 by construction (f2llm's
int8 export sits 0.937), so this mode reports a number and exits 0. It also
proves the MRL mirror independently: the burn side slices through
`embedder::mrl_truncate`, the ort side inside `GemmaEmbedder::infer`.

## Results

See `REPORT.md` in this directory.
