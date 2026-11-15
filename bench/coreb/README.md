---
license: apache-2.0
pretty_name: "CoREB: Code Retrieval and Reranking Benchmark"
task_categories:
  - feature-extraction
  - text-retrieval
language:
  - en
  - code
tags:
  - code-embedding
  - code-retrieval
  - reranking
  - benchmark
  - graded-relevance
size_categories:
  - 1K<n<10K
configs:
  - config_name: code_corpus
    data_files:
      - split: release_v2602
        path: release_v2602/code_corpus-release_v2602-00000-of-00001.parquet
      - split: release_v2603
        path: release_v2603/code_corpus-release_v2603-00000-of-00001.parquet
  - config_name: text_corpus
    data_files:
      - split: release_v2602
        path: release_v2602/text_corpus-release_v2602-00000-of-00001.parquet
      - split: release_v2603
        path: release_v2603/text_corpus-release_v2603-00000-of-00001.parquet
  - config_name: text2code_queries
    data_files:
      - split: release_v2602
        path: release_v2602/text2code_queries-release_v2602-00000-of-00001.parquet
      - split: release_v2603
        path: release_v2603/text2code_queries-release_v2603-00000-of-00001.parquet
  - config_name: text2code_qrels
    data_files:
      - split: release_v2602
        path: release_v2602/text2code_qrels-release_v2602-00000-of-00001.parquet
      - split: release_v2603
        path: release_v2603/text2code_qrels-release_v2603-00000-of-00001.parquet
  - config_name: code2code_queries
    data_files:
      - split: release_v2602
        path: release_v2602/code2code_queries-release_v2602-00000-of-00001.parquet
      - split: release_v2603
        path: release_v2603/code2code_queries-release_v2603-00000-of-00001.parquet
  - config_name: code2code_qrels
    data_files:
      - split: release_v2602
        path: release_v2602/code2code_qrels-release_v2602-00000-of-00001.parquet
      - split: release_v2603
        path: release_v2603/code2code_qrels-release_v2603-00000-of-00001.parquet
  - config_name: code2text_queries
    data_files:
      - split: release_v2602
        path: release_v2602/code2text_queries-release_v2602-00000-of-00001.parquet
      - split: release_v2603
        path: release_v2603/code2text_queries-release_v2603-00000-of-00001.parquet
  - config_name: code2text_qrels
    data_files:
      - split: release_v2602
        path: release_v2602/code2text_qrels-release_v2602-00000-of-00001.parquet
      - split: release_v2603
        path: release_v2603/code2text_qrels-release_v2603-00000-of-00001.parquet
---

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://hq-bench.github.io/coreb-page/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.04615-b31b1b.svg)](https://arxiv.org/abs/2605.04615)
[![Reranker](https://img.shields.io/badge/HuggingFace-Reranker-yellow)](https://huggingface.co/hq-bench/coreb-code-reranker)
[![Code](https://img.shields.io/badge/GitHub-Code-black)](https://github.com/hq-bench/coreb)
[![PyPI](https://img.shields.io/pypi/v/coreb)](https://pypi.org/project/coreb/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

# CoREB: Code Retrieval and Reranking Benchmark

## News

- **[2026-06-02]** CoREB is now integrated into the [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard) as a domain-specific benchmark, and available via `mteb.get_benchmark("CoREB")` in the [mteb](https://github.com/embeddings-benchmark/mteb) Python package.
- **[2026-05-07]** [CoREB-Reranker](https://huggingface.co/hq-bench/coreb-code-reranker) (merged weights) released on Hugging Face.
- **[2026-05-06]** [CoREB paper](https://arxiv.org/abs/2605.04615) released on arXiv.
- **[2026-05-06]** Code ([coreb](https://github.com/hq-bench/coreb)), model ([coreb-code-reranker](https://huggingface.co/hq-bench/coreb-code-reranker)) and benchmark set ([coreb](https://huggingface.co/datasets/hq-bench/coreb)) open-sourced on GitHub & Hugging Face.

**CoREB** is a contamination-limited, graded-relevance benchmark for evaluating code embedding and reranking models across three retrieval tasks, built from counterfactually rewritten [LiveCodeBench](https://livecodebench.github.io/) problems in five programming languages.

## Key Features

- **Graded relevance**: 3-level qrel scheme (rel=2 positive, rel=1 hard negative, absent = easy negative) -- hard negatives are same-problem distractors that penalize nDCG when retrieved above true positives
- **Contamination-limited**: Problems are counterfactually rewritten from LiveCodeBench to reduce training data leakage
- **5 programming languages**: Python, C++, Java, Go, Ruby
- **2 code generators**: claude-sonnet-4-5 and gemini-3-flash
- **Problem-disjoint train/test splits**: `release_v2602` (training, Sep 2024--Jan 2025) and `release_v2603` (testing, Jan--Apr 2025) cover non-overlapping contest windows
- **Drop-in evaluation**: Compatible with standard IR evaluation (pytrec_eval) using `relevance_level=2`

## Tasks

| Task | Abbreviation | Query | Target | Description |
|------|-------------|-------|--------|-------------|
| **Text-to-Code** | T2C | Natural-language description | Code solution | Retrieve code implementations from problem descriptions |
| **Code-to-Code** | C2C | Code in language A | Code in language B | Find equivalent implementations across languages |
| **Code-to-Text** | C2T | Code snippet | Problem description | Retrieve the problem statement that a code snippet solves |

## Releases

| Release | Problems | Code corpus | Text corpus | Queries | Qrels | Purpose |
|---------|----------|-------------|-------------|---------|-------|---------|
| `release_v2602` | 167 | 1,670 | 835 | 2,604 | 11,810 | Training |
| `release_v2603` | 175 | 1,744 | 875 | 2,601 | 12,017 | Testing |

Both releases use **graded relevance**: `relevance=2` (positive) and `relevance=1` (hard negative).
Evaluation should set `relevance_level=2` so only rel>=2 counts as relevant for nDCG, Recall, MAP, and MRR.

## Dataset Structure

8 configs x 2 splits:

| Config | v2603 Rows | Description |
|--------|-----------|-------------|
| `code_corpus` | 1,744 | Code solutions (5 languages, 2 generator models) |
| `text_corpus` | 875 | Problem descriptions (175 original + 700 LLM noise) |
| `text2code_queries` | 1,123 | T2C queries (canonical, full, search subtasks) |
| `text2code_qrels` | 5,950 | T2C relevance judgments (2,814 pos + 3,136 hard neg) |
| `code2code_queries` | 278 | C2C queries (cross-language, mono-language) |
| `code2code_qrels` | 1,457 | C2C relevance judgments (623 pos + 834 hard neg) |
| `code2text_queries` | 1,200 | C2T queries (canonical, full, match subtasks) |
| `code2text_qrels` | 4,610 | C2T relevance judgments |

### Relevance Scheme

| Level | Label | Meaning |
|-------|-------|---------|
| `relevance=2` | Positive | T2C: same-problem code that passed all tests; C2T: correct problem description; C2C: correct cross-language translation |
| `relevance=1` | Hard negative | T2C: same-problem code that failed tests; C2T: LLM noise texts; C2C: failed solutions or excluded-by-subtask correct solutions |
| absent | Easy negative | Not in qrels; other corpus items |

Hard negatives (rel=1) appear in qrel files and act as in-corpus distractors. If a model retrieves them at top positions, they penalize nDCG. This makes evaluation strictly harder than binary relevance.

## Usage

### Load the Dataset

```python
from datasets import load_dataset

# Load v2603 release (test split)
code_corpus = load_dataset("hq-bench/coreb", "code_corpus", split="release_v2603")
text_corpus = load_dataset("hq-bench/coreb", "text_corpus", split="release_v2603")

# Load task-specific queries and qrels
t2c_queries = load_dataset("hq-bench/coreb", "text2code_queries", split="release_v2603")
t2c_qrels = load_dataset("hq-bench/coreb", "text2code_qrels", split="release_v2603")

print(f"Code corpus: {len(code_corpus)} documents")
print(f"T2C queries: {len(t2c_queries)} queries, {len(t2c_qrels)} qrels")
```

### Install and Run Evaluation

```bash
pip install coreb           # core package
pip install coreb[hf]       # + HuggingFace transformers backend
pip install coreb[gemini]   # + Google Gemini API
pip install coreb[all]      # everything
```

```python
from coreb_runner.benchmark import (
    load_jsonl,
    convert_corpus_to_coir_format,
    convert_queries_to_coir_format,
    convert_qrels_to_coir_format,
    EvaluateRetrieval,
    DenseRetrievalExactSearch,
    create_model_wrapper,
)

# Load data (from local JSONL files or convert from HF datasets)
corpus = convert_corpus_to_coir_format(load_jsonl("code_corpus.jsonl"))
queries = convert_queries_to_coir_format(load_jsonl("text2code_queries.jsonl"))
qrels = convert_qrels_to_coir_format(load_jsonl("text2code_qrels.jsonl"))

# Create model wrapper
model = create_model_wrapper("jinaai/jina-embeddings-v3", model_type="huggingface")

# Run retrieval + evaluation
retriever = DenseRetrievalExactSearch(model, batch_size=64)
evaluator = EvaluateRetrieval(retriever, k_values=[1, 3, 5, 10])
results = evaluator.retrieve(corpus, queries)
ndcg, _map, recall, precision = evaluator.evaluate(qrels, results, evaluator.k_values)

print(f"nDCG@10: {ndcg['NDCG@10']:.4f}")
print(f"Recall@10: {recall['Recall@10']:.4f}")
```

### Graded Relevance in Evaluation

CoREB uses `relevance_level=2` -- only rel>=2 items count as relevant for binary metrics (Recall, MAP, Precision). Hard negatives (rel=1) penalize nDCG by occupying top ranks with zero gain but do not inflate Recall/MRR.

```python
# The EvaluateRetrieval class handles this automatically:
# - rel=1 (hard negatives) are zeroed out for nDCG computation
# - relevance_level=2 is set for pytrec_eval binary metrics
print(f"Relevance threshold: {EvaluateRetrieval.RELEVANCE_LEVEL}")  # 2
```

## Data Format

### Code Corpus

Each row contains a code solution with metadata:

| Field | Type | Description |
|-------|------|-------------|
| `code_id` | string | Unique identifier (e.g., `code_v202603_00001`) |
| `code` | string | Full source code |
| `language` | string | Programming language (`python`, `cpp`, `java`, `go`, `ruby`) |
| `model` | string | Generator model (`claude-sonnet-4-5` or `gemini-3-flash`) |
| `code_length` | int | Character count |
| `meta_source_problem_id` | string | Source problem identifier |
| `meta_solution_key` | string | Model + language key |
| `meta_passed` | bool | Whether solution passed all test cases |
| `meta_pass_rate` | float | Fraction of test cases passed |

### Text Corpus

Each row contains a problem description (original or LLM-generated noise):

| Field | Type | Description |
|-------|------|-------------|
| `text_id` | string | Unique identifier (e.g., `text_v202603_00001`) |
| `text` | string | Problem description |
| `text_style` | string | Style (`title_plus_description` for originals, `noise_*` for hard negatives) |
| `text_length` | int | Character count |
| `meta_source_problem_id` | string | Source problem identifier |

### Queries

| Field | Type | Description |
|-------|------|-------------|
| `query_id` | string | Unique identifier (e.g., `q_t2c_canonical_retro_any_0001`) |
| `query` | string | Query text or code |
| `subtask` | string | Subtask name (e.g., `t2c_canonical_retro_python`) |
| `query_type` | string | Query type (e.g., `language_agnostic`, `language_specific`) |
| `language_constraint` | string | Target language (`any`, `python`, `cpp`, etc.) |

### Qrels (Relevance Judgments)

| Field | Type | Description |
|-------|------|-------------|
| `query_id` | string | Query identifier |
| `doc_id` | string | Document identifier |
| `relevance` | int | Relevance level (2 = positive, 1 = hard negative) |

## Benchmark Results (release_v2603, nDCG@10)

| Rank | Model | Avg | T2C | C2C | C2T |
|------|-------|-----|-----|-----|-----|
| 1 | gemini-embedding-2 | 0.639 | 0.434 | 0.698 | 0.784 |
| 2 | CodeRankEmbed-7B | 0.623 | 0.443 | 0.659 | 0.766 |
| 3 | jina-code-embeddings-1.5b | 0.607 | 0.414 | 0.671 | 0.735 |
| 4 | CodeRankEmbed-0.5B | 0.604 | 0.430 | 0.657 | 0.725 |
| 5 | jina-code-embeddings-0.5b | 0.596 | 0.386 | 0.677 | 0.725 |
| 6 | SFR-Embedding-2_R-4B | 0.547 | 0.407 | 0.500 | 0.735 |
| 7 | Qwen3-Embedding-4B | 0.495 | 0.390 | 0.392 | 0.704 |
| 8 | SFR-Embedding-2_R-1.7B | 0.485 | 0.383 | 0.383 | 0.690 |
| 9 | Qwen3-Embedding-0.6B | 0.443 | 0.349 | 0.384 | 0.597 |
| 10 | SFR-Embedding-2_R-0.6B | 0.439 | 0.344 | 0.334 | 0.641 |
| 11 | Qwen3-Embedding-8B | 0.428 | 0.328 | 0.320 | 0.635 |

### Key Findings

- **Task difficulty**: C2T (easiest, ~0.78) >> C2C (~0.70) >> T2C (hardest, ~0.43). This ordering holds for all 11 models.
- **Code-specialized models dominate**: CodeRankEmbed-0.5B (0.604) outperforms Qwen3-Embedding-8B (0.428) despite 16x fewer parameters.
- **T2C `search` subtask is near-impossible**: All models score near 0 on T2C search queries, which require purely semantic generalization with no exact problem match in the corpus.
- **Reranking**: Off-the-shelf rerankers consistently hurt code retrieval. Our fine-tuned [CoREB-Reranker](https://huggingface.co/hq-bench/coreb-code-reranker) is the only reranker achieving positive gains across all three tasks.

## Citation

```bibtex
@article{xue2026coreb,
  title={Beyond Retrieval: A Multitask Benchmark and Model for Code Search},
  author={Xue, Siqiao and Liao, Zihan and Qin, Jin and Zhang, Ziyin and Mu, Yixiang and Zhou, Fan and Yu, Hang},
  journal={arXiv preprint arXiv:2605.04615},
  year={2026},
  url={https://arxiv.org/abs/2605.04615}
}
```

## License

Apache 2.0
