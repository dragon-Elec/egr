#!/usr/bin/env python3
"""hs-embed-1 bi-encoder: tokenizer + int8 ONNX, mean pooling, L2 cosine.

Shape, read from the checkpoint (not the model card):
  config.json              ModernBertModel, 7 layers, hidden 384, 6 heads,
                           intermediate 1152, vocab 256000, 8192 positions,
                           global_attention_every_n_layers 3, local 128.
  1_Pooling/config.json    pooling_mode_mean_tokens true, everything else false,
                           include_prompt true.
  config_sentence_transformers.json  prompts {"query": "", "document": ""} and
                           default_prompt_name null -> ZERO ceremony strings.
  modules.json             only Transformer + Pooling: no Normalize module, so the
                           ONNX output is NOT L2-normalised; we normalise for cosine.
  onnx/model.onnx          inputs input_ids, attention_mask (int64); output
                           last_hidden_state [batch, seq, 384]; 152,245,964 B.

Memory discipline: egr's attention rule, rows x max_len^2 <= 1e6, batches sorted
by length (a padded batch ignoring this requested a 28 GB arena on an earlier
probe). One model per process.
"""
import resource

import numpy as np

ATTENTION_UNITS = 1_000_000  # egr EGR_ATTENTION_UNITS default
DEFAULT_MODEL = "/media/ray/data/scratch/egr-hs1e/models/hs-embed-1"


def rss_mb() -> float:
    """Process PEAK RSS in MB (ru_maxrss is KB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sub_batches(lens: list[int], budget: int = ATTENTION_UNITS) -> list[list[int]]:
    """egr's rule: sort by length, split so rows x max_len^2 <= budget."""
    order = sorted(range(len(lens)), key=lambda i: lens[i])
    out, i = [], 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * max(lens[k] for k in order[i:j + 1]) ** 2 <= budget:
            j += 1
        out.append(order[i:j])
        i = j
    return out


def pad(tok_rows: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    L = max(len(t) for t in tok_rows)
    ids = np.zeros((len(tok_rows), L), dtype=np.int64)
    mask = np.zeros((len(tok_rows), L), dtype=np.int64)
    for r, t in enumerate(tok_rows):
        ids[r, : len(t)] = t
        mask[r, : len(t)] = 1
    return ids, mask


def l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, 1e-12, None)


class HsEmbed:
    name = "hs-embed-1"

    def __init__(self, model_dir: str = DEFAULT_MODEL, max_tok: int = 8192,
                 threads: int = 6, arena: bool = True):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
        self.tok.enable_truncation(max_length=max_tok)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = arena
        # Throughput settings, from egr's measured default (AGENTS.md §2.1): one
        # session, one serial queue, all PHYSICAL cores per call. Two concurrent
        # queries measured 0.76x throughput; a batcher measured 0.58x from padding.
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            f"{model_dir}/onnx/model.onnx", so, providers=["CPUExecutionProvider"]
        )
        self.out = self.sess.get_outputs()[0].name  # last_hidden_state
        self.max_tok = max_tok

    # zero ceremony: both prompts are the empty string
    def ceremony_query(self, q: str) -> str:
        return q

    def ceremony_doc(self, name: str, body: str) -> str:
        return body

    def encode(self, texts: list[str]) -> list[list[int]]:
        return [self.tok.encode(t).ids for t in texts]

    def embed(self, texts: list[str], dim: int | None = None,
              batch_ids: list[list[int]] | None = None) -> np.ndarray:
        """Embed batch. `dim` truncates the 384-dim vector then re-normalises (MRL)."""
        toks = batch_ids if batch_ids is not None else self.encode(texts)
        out: list[np.ndarray | None] = [None] * len(toks)
        for rows in sub_batches([len(t) for t in toks]):
            ids, mask = pad([toks[k] for k in rows])
            lh = self.sess.run([self.out], {"input_ids": ids, "attention_mask": mask})[0]
            m = mask[..., None].astype(np.float32)
            pooled = (lh * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            pooled = l2(pooled)
            for r, k in enumerate(rows):
                out[k] = pooled[r]
        arr = np.array(out, dtype=np.float32)
        if dim is not None and dim < arr.shape[1]:
            # MRL: truncate, then re-normalise (the prefix is not unit length).
            arr = l2(arr[:, :dim])
        return arr

    def lengths(self, texts: list[str]) -> list[int]:
        """Token counts only; the id lists are dropped immediately."""
        return [len(self.tok.encode(t).ids) for t in texts]

    def embed_sorted(self, texts: list[str], page: int = 192, dim: int | None = None,
                     label: str = "") -> np.ndarray:
        """Embed length-SORTED pages: each page's rows share a shape, so ORT's
        arena sees few distinct (batch, seq) pairs and the padded waste is small.

        Memory rule (Ray, 2026-11-26): bucket by length, cap rows x max_len^2
        before the forward, and free each page's id lists instead of holding
        1,744 documents' worth. A 28-row padded batch once asked ORT for a 28.6 GB
        attention arena; the cap is what prevents it.
        """
        lens = self.lengths(texts)
        order = sorted(range(len(texts)), key=lambda i: lens[i])
        width = dim if dim is not None and dim < 384 else 384
        out = np.zeros((len(texts), width), dtype=np.float32)
        for p0 in range(0, len(order), page):
            idx = order[p0:p0 + page]
            ids = [self.tok.encode(texts[i]).ids for i in idx]
            vecs = self.embed([], dim=dim, batch_ids=ids)
            out[idx] = vecs
            if p0 % (page * 5) == 0:
                print(f"  {label} {p0 + len(idx)}/{len(texts)} "
                      f"tok {lens[idx[0]]}-{lens[idx[-1]]} peak RSS {rss_mb():.0f} MB",
                      flush=True)
        return out
