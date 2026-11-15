# CoREB T2C baseline (v2603)

Current stack: `egr quick --json --k 10` over the materialized code corpus
(one file per doc, named by code_id). Graded scheme: rel=2 gain 2.0, rel=1 gain 0.5.

| metric | value |
|---|---|
| release | v2603 |
| subset | full |
| n_queries | 1123 |
| n_scored | 1123 |
| n_failed | 0 |
| graded_ndcg@10 | 0.2607 |
| recall@10_rel2 | 0.3206 |
| mean_total_ms | 1947.8 |
| mean_total_s | 1.95 |

## By sub_query_type

recall@10_rel2 is conditioned on rel=2 relevant docs existing for the
query (n_rel2 = how many scored queries in that type had any).

| sub_query_type | n | graded ndcg@10 | rel2 recall@10 | n_rel2 |
|---|---|---|---|---|
| abbreviated | 428 | 0.3714 | 0.4610 | 428 |
| algorithm_search | 189 | 0.0015 | 0.0026 | 189 |
| description_search | 78 | 0.0034 | 0.0064 | 78 |
| full_description | 428 | 0.3112 | 0.3780 | 428 |

Corpus: 1744 files, 2.50 MB.
Per-query ranks: `bench/coreb/results/baseline_v2603_t2c.jsonl`.
Errors (if any): `bench/coreb/results/errors.log`.
