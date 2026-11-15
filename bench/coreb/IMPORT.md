# CoREB — pulled 2026-11-15

Source: huggingface.co/datasets/hq-bench/coreb (Apache-2.0), arXiv 2605.04615.
16 parquets + README, 4.6 MB total. SHAs in SHA256SUMS (run from this dir).

Contamination-proof by construction: problems counterfactually rewritten from
LiveCodeBench (Python, C++, Java, Go, Ruby) by claude-sonnet-4.5 / gemini-3-flash.
Graded qrels: rel=2 true positive, rel=1 same-problem HARD NEGATIVE distractor.
Nominal "train" release: release_v2602 (Sep 2024–Jan 2025 contests);
test release: release_v2603 (Jan–Apr 2025). Both pulled.

Shape (need to know for harness design):
- T2C: 1165 + 1123 queries; C2C: 169 + 278; C2T: 1270 + 1200.
- code_corpus: 1670 + 1744 docs, median ~1.2 KB, max ~5.3 KB (FITS ONE EGR CHUNK).
- text_corpus: 835 + 875 docs, median ~2.4 KB.
- ~3.3K positive + ~15.4K hard-negative qrels per release.

Why we pulled it: only public rerank track with graded hard negatives in code
(memory #3134: no small cross-encoder has code evidence anywhere else).
Deployment shape fits egr exactly: corpus is per-problem snippet files, small
enough for the potions gate; hard negatives are the "distractor outranks the
answer" shape the probe corpus keeps catching. Riding etcin-17m through the
T2C rerank tests whether its gate parity survives contamination-free data.

Harness runner: mteb.get_benchmark("CoREB") if we adopt mteb, or a plain
pandas+egr driver (corpus dir -> egr quick --json / index+search --json).
Parquet reader venv: /tmp/opencode/parquet-venv (pandas 3.1.1 + pyarrow).
