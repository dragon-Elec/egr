#!/usr/bin/env python
"""Run hindsight-ai/hs-rerank-1 (ModernBertForSequenceClassification, ONNX logits
head included) over the SAME three strata the ettin eval gate used. ONE model per
process, `env -u ORT_DYLIB_PATH`.

Ceremony replicated from rerank_run.py: plain cross-encoder PAIR encoding
tokenizers (query, doc) -> <bos> q <eos> doc <eos>, NO prefixes (README has no
prompt format; the README sanity case reproduces to 4 dp). Score = raw logit,
rank by descending logit. Same attention-budget sub-batching (rows x max_len^2
<= 1e6).

Stratum shapes (kept separate, as in the ettin gate):
  probe   : candidate = 110-word slice of the committed chunk body, answer =
            best rank of any rel_in_union chunk (probe_pools/probe_chunks.json)
  cosqa   : pool_a/pool_b from bench/data/pools_cosqa.json, docs = subset_cosqa
  csn_py  : same, csn-py, 660-char slices (already the subset text)

Usage: run_hsrank.py --dataset cosqa|csn_py|probe --out <path> [--warmup]
Writes the ranks JSON incrementally (every 50 queries) and prints a timing/RSS line.
"""
import argparse, json, os, sys, time, resource
import numpy as np
import onnxruntime as ort

EGR = "/media/ray/data/maintainance/basic-RE/egr"
GATE = f"{EGR}/bench/ettin-reranker/results/eval-gate"
PROBE = "/tmp/opencode/hsrank-probe"
MODEL = f"{PROBE}/onnx/model.onnx"
TOK = f"{PROBE}/tokenizer.json"
ATTENTION_UNITS = 1_000_000  # egr's EGR_ATTENTION_UNITS default
SLICE_WORDS = 110            # quick's rerank unit (mod.rs SLICE_WORDS)


def rss_mb():
    # ru_maxrss is KB on Linux; this is the process PEAK.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def og_session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def sub_batches(enc, budget=ATTENTION_UNITS):
    """egr's rule: sort by length, split so rows x max_len^2 <= budget."""
    order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids))
    out, i = [], 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * max(len(enc[k].ids) for k in order[i:j + 1]) ** 2 <= budget:
            j += 1
        out.append(order[i:j])
        i = j
    return out


def pad(rows, enc):
    maxlen = max(len(enc[k].ids) for k in rows)
    ids = np.zeros((len(rows), maxlen), dtype=np.int64)
    mask = np.zeros((len(rows), maxlen), dtype=np.int64)
    for r, k in enumerate(rows):
        e = enc[k]
        ids[r, :len(e.ids)] = e.ids
        mask[r, :len(e.attention_mask)] = e.attention_mask
    return ids, mask


class HsRank:
    """Cross-encoder, export head included: last output `logits` [batch, 1]."""

    def __init__(self):
        t0 = time.time()
        self.sess = og_session(MODEL)
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(TOK)
        self.out = self.sess.get_outputs()[0].name  # 'logits'
        self.load_s = time.time() - t0

    def score(self, query, docs):
        enc = self.tok.encode_batch([(query, d) for d in docs])
        out = np.zeros(len(enc), dtype=np.float32)
        for rows in sub_batches(enc):
            ids, mask = pad(rows, enc)
            logits = self.sess.run([self.out], {"input_ids": ids, "attention_mask": mask})[0]
            for r, k in enumerate(rows):
                out[k] = logits[r, 0]
        return out


def slice_words(body, n=SLICE_WORDS):
    return " ".join(body.split()[:n])


def run_dataset(m, ds, out_path, times):
    pools = json.load(open(f"{EGR}/bench/data/pools_{ds}.json"))
    subset = json.load(open(f"{EGR}/bench/data/subset_{ds}.json"))
    docs = [r["text"] for r in subset]
    out = []
    for p in pools:
        rec = {"query": p["query"], "rel_slot": p["rel_slot"]}
        for pool in ("pool_a", "pool_b"):
            slots = p[pool]
            if p["rel_slot"] not in slots:
                rec[pool] = {"rank": None, "rel_absent": True}
                continue
            t1 = time.time()
            scores = m.score(p["query"], [docs[s] for s in slots])
            times.append(time.time() - t1)
            order = np.argsort(-scores)
            rank = int(np.where(order == slots.index(p["rel_slot"]))[0][0]) + 1
            rec[pool] = {"rank": rank}
        out.append(rec)
        if len(out) % 50 == 0:
            json.dump(out, open(out_path, "w"))
    json.dump(out, open(out_path, "w"))
    return out


def run_probe(m, out_path, times):
    pools = json.load(open(f"{GATE}/probe_pools.json"))
    chunks = json.load(open(f"{GATE}/probe_chunks.json"))
    out = []
    for p in pools:
        union = p["union"]
        texts = [slice_words(chunks[i]["body"]) for i in union]
        t1 = time.time()
        scores = m.score(p["query"], texts)
        times.append(time.time() - t1)
        order = np.argsort(-scores)
        relset = set(p["rel_in_union"])
        best_rank = None
        for rank_pos, i in enumerate(order, 1):
            if union[i] in relset:
                best_rank = rank_pos
                break
        out.append({"query": p["query"], "targets": p["targets"],
                    "best_rank": best_rank, "n_union": len(union),
                    "n_rel": len(p["rel_in_union"])})
        if len(out) % 10 == 0:
            json.dump(out, open(out_path, "w"))
    json.dump(out, open(out_path, "w"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cosqa", "csn_py", "probe"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    m = HsRank()
    print(f"load {m.load_s:.2f}s  RSS after load {rss_mb():.1f} MB", flush=True)

    times = []
    t0 = time.time()
    if a.dataset == "probe":
        out = run_probe(m, a.out, times)
        hit1 = sum(1 for o in out if o["best_rank"] == 1)
        hit3 = sum(1 for o in out if o["best_rank"] and o["best_rank"] <= 3)
        print(f"hs1/probe: top1 {hit1}/{len(out)}, top3 {hit3}/{len(out)}", flush=True)
    else:
        out = run_dataset(m, a.dataset, a.out, times)
    total = time.time() - t0
    per28 = (sum(times) / len(times)) if times else float("nan")
    print(f"hs1/{a.dataset}: {len(out)} queries in {total:.1f}s  "
          f"per-28-call {per28*1000:.0f} ms  calls={len(times)}  "
          f"peak RSS {rss_mb():.1f} MB -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
