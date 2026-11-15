# StackOverflow-QA (CoIR stratum) — pulled 2026-11-15

Source: huggingface.co/datasets/CoIR-Retrieval/stackoverflow-qa-queries-corpus.
27.7 MB, 2 parquets, sha-verified.

Structure (validated by direct read):
- 19,931 paired rows: queries[i] (an error report / question with stack trace)
  -> corpus[i] (the accepted answer text). Same-index pairing; _id q<i>/d<i>.
- Partitions: train 13,951 / val 3,986 / **test 1,994**.

Why pulled: the GENERALIST stratum our bench shelf lacked. CoREB and CoSQA are
code-in-code; this is prose-over-prose — error messages, stack traces, ops
prose — which is exactly egr's probe-corpus shape (logs, runbooks, errors) and
the shape that broke LateOn (CoIR code-QA training diet, prose out of domain).
A reranker/embedder that must serve "any text on disk" needs a prose stratum,
not just code strata.

Contamination status: UNCHECKED per-model. CoIR is public training material
for several embedding models (f2llm zs50 on CoIR overall); treat scores here
as continuity/regression evidence until a model's zero-shot status is read off
its card. Not a replacement for bench/coreb on judge decisions.

Pairing note for harness design: relevance is same-index 1:1, binary only —
for pool-style eval, sample distractors from other rows (the eval-gate Pool A
shape: 1 relevant + 27 random).
