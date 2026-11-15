# bekko-embedding-v1-a25m — ONNX probe on egr's stack (2026-11-15)

Probed in-house (no lane): official recommended ONNX (`onnx/model.onnx`, fp32 layers +
int8 embedding table, 199,300,251 B, sha256 `d676a3d4f769e63de4bf6778068761eced1721f29b1b6909e94b3f9544e2edd3`),
tokenizer sha `8bd47075…ce1392`. Card facts confirmed from configs: ModernBERT 13 layers,
hidden 384, MLP 1152, 6 heads, **256k vocab**, ctx 8192, sliding-128 + full attn every 3rd
layer, **mean pooling**, **zero ceremony** (empty query/document prompts) + cosine.

## Sanity: model quality works

"how to rotate aws credentials" vs 3 chunks: AWS-rotate docs 0.68/0.70, cooking distractor
0.15/0.17. Load 0.39 s, idle RSS 253 MB (weights floor; measured RSS-delta).

## Latency on THIS box (python + ORT 1.27, intra=6/inter=1)

| shape | wall time | µs/token |
|---|---|---|
| 28×160 (quick rerank shape) | 774 ms | 172 |
| 32×700 (egr chunk shape) | 8,107 ms | 358 |
| 32×512 | 4,930 ms | 301 |
| 32×256 | 1,836 ms | 224 |
| 32×128 | 663 ms | 162 |
| 1×700 | 118 ms | 169 |

## ROOT CAUSE (from ORT op-level profiling + graph dissection)

**The sliding window is not actually implemented in this ONNX export — attention computes
full L×L score grids and MASKS the non-window cells, so cost scales quadratic like plain
full attention.** Evidence:

1. **No window/band/roll/unfold ops anywhere in the graph** (op census: MatMul 79, Mul 135,
   Slice 78, Gather 59, Softmax 26, LayerNormalization 27 — zero windowing ops). The 104
   Slice calls inside attn are mask shaping (76 ms total), not banding.
2. **Per-token attention cost GROWS with sequence length**: 117 µs/tok at L=128 →
   325 µs/tok at L=700 (2.8× for 5.5× length). A true windowed implementation is flat
   beyond the 128-token window; quadratic attention's per-token cost grows ∝ L. The
   measured curve is the quadratic signature.
3. **Softmax alone costs 293 ms at 8×700** — full 700×700 score grids per head.
4. Stage split at 8×700: **attn 58% / MLP 33% / everything else 9%**. At 32×128 it flips:
   attn 36% / MLP 51% — even where attention is cheap, ORT's MLP MatMul kernels for this
   shape are slow (f2llm's int8 MLP kernels beat them per token at egr's shapes).

So the card's "sliding window = 2/3 of layers O(n)" is true **only on backends with a
dedicated banded-attention kernel** (their OpenVINO build; GPU). On rust-ORT the export
pays full quadratic compute on every layer. bekko on ORT inherits f2llm's exact structural
weakness (full global attention) while adding a slower MLP — the "wrong backend" claim on
the card is confirmed by mechanism, not just their 6.1× OpenVINO number.

Initializer census: `tok_embeddings.weight` int8 [256000×384] = 98.3M elems (the HAKARI
int8-table pattern), 80 fp32 tensors = 25.2M elems (the layers).

## What can be done (ranked, none cheap)

1. **Nothing in ORT config-land** — session opts, thread counts, batch splitting: tried,
   no meaningful gain (sub-batching 4×700 → 241 µs/tok, 16×350 → 217; curve unchanged).
2. **Graph surgery to real banded attention** — rewriting attention into windowed kernels
   ORT doesn't ship = an export-engineering lane (weeks-class), not egr's job.
3. **OpenVINO runtime** — where the architecture's speed actually exists, but egr ships
   rust-ORT (static binary); swapping runtimes is a deployment-contract change, not a knob.
4. **Quantize the fp32 layers** — attacks the 33-51% MLP share only; rank-loss risk is the
   same class we measured twice as unusable for rerankers (Spearman ~0.64); and attention
   (the dominant term at chunk length) is untouched.
5. **Cap chunks at ≤128-256 tokens** — makes bekko fast but defeats its entire value
   proposition (long-context quality; LongEmbed 0.7319) and would re-shard egr's chunker.

## Verdict

bekko-a25m on our stack = **quality-verified, runtime-wrong**. Watchlist with precondition
verbatim: *re-enters when a banded-attention ONNX export exists (ours or upstream), or
egr ever ships an OpenVINO backend.* Not an index-seat challenger on rust-ORT today; f2llm
stays. Judge seat unaffected (hs1). Artifacts: probe scripts + profiles in this dir;
weights staged under models/ per convention (gitignored, SHA256SUMS tracked).

**Contamination note:** bekko's card numbers (NanoMMTEB, LongEmbed, BEIR) are author-run;
its zero-shot column on the CSVs in `tmp/` (now `bench/model-reports/`) showed CodeRAG
62.08 vs f2llm 56.46 (bekko win) but CoREB 55.76 vs 50.73 and RTEB 54.31 vs 53.53 (f2llm
wins) on zs100 rows — so even its quality case on code is split, not dominant.
