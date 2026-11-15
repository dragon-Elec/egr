# CoSQA — pulled 2026-11-15

Source: huggingface.co/datasets/CoIR-Retrieval/cosqa (CoIR project).
3.3 MB, 5 parquets, sha-verified.

Structure (validated by reading the parquets):
- corpus + queries: 20,604 doc/query rows each, `partition` column splits them.
- data/test.parquet = the qrels: 500 (query-id, corpus-id, score=1) triples.
  train 226 KB / valid 7 KB splits also present.
- Binary relevance only (no hard negatives — this is the CoIR shape, NOT CoREB).

Why pulled: this is the test set our eval gate already used (n=150 sample of the
500 test qrels) — now in-repo so the gate strata are reproducible without a
parquet re-download. It is CONTAMINATED evidence for f2llm/LateOn (cosqa is in
their training data, zs50) — use for regression continuity, never for seat
decisions. Judge decisions use bench/coreb (graded hard negatives,
contamination-proof).

Note: CoIR's cosqa corpus rows carry a `title` — ceremony: query/doc prefixes
for f2llm replication live in the eval-gate harness (bench/ettin-reranker/).
