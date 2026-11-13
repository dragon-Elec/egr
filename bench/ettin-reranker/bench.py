#!/usr/bin/env python
"""Bench ONE model variant (ONE precision) in ONE process.
Usage: bench.py <model_dir> <onnx_file> [--latency] [--fid] [--tag NAME]
Saves scores to scores_<tag>.npy for later fp32-vs-int8 comparison.
"""
import os, sys, time, json, math, argparse, random
import numpy as np
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import pick_queries, make_candidate_set, distract_pool, encode

PROBE = "/tmp/opencode/ettin-probe"

def load_safetensors(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        out = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dtype = np.dtype({"F32": "<f4", "F16": "<f2", "BF16": "<u2" if False else "<f2",
                               "F64": "<f8", "I64": "<i8", "I32": "<i4"}[meta["dtype"]])
            a = np.frombuffer(f.read(meta["data_offsets"][1] - meta["data_offsets"][0]), dtype=dtype)
            out[k] = a.reshape(meta["shape"])
        return out

class Head:
    """sentence-transformers head: cls pool -> Dense/GELU -> LayerNorm -> Dense->1"""
    def __init__(self, model_dir):
        self.d2 = load_safetensors(os.path.join(model_dir, "2_Dense_model.safetensors"))["linear.weight"]
        ln = load_safetensors(os.path.join(model_dir, "3_LayerNorm_model.safetensors"))
        self.ln_w, self.ln_b = ln["norm.weight"], ln["norm.bias"]
        d4 = load_safetensors(os.path.join(model_dir, "4_Dense_model.safetensors"))
        self.w4, self.b4 = d4["linear.weight"], d4.get("linear.bias")

    @staticmethod
    def _gelu(x):
        erf = np.vectorize(math.erf)
        return x * 0.5 * (1.0 + erf(x / math.sqrt(2.0)))

    def __call__(self, last_hidden):
        x = last_hidden[:, 0, :]                      # CLS pooling
        x = self._gelu(x @ self.d2.T)               # Dense 256->256, GELU, no bias
        x = (x - x.mean(-1, keepdims=True)) / (x.var(-1, keepdims=True) + 1e-5) ** 0.5
        x = x * self.ln_w + self.ln_b               # LayerNorm
        return (x @ self.w4.T + (self.b4 if self.b4 is not None else 0)).ravel()  # -> score

def build_sets(n_queries=8):
    """Deterministic candidate sets: chunk shape + slice shape per query."""
    chosen = pick_queries(n=n_queries, seed=101)
    assert len(chosen) == n_queries, f"only {len(chosen)} queries resolved"
    pool = distract_pool([f for _, f in chosen], seed=42)
    sets = {}
    for qi, (q, fpath) in enumerate(chosen):
        for shape in ("chunk", "slice"):
            rng = random.Random(1000 + qi * 10 + (shape == "slice"))
            sets[(qi, shape)] = (q, fpath, make_candidate_set(q["query"], fpath, pool, rng, shape))
    return chosen, sets

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("onnx")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--skip-latency", action="store_true")
    args = ap.parse_args()

    chosen, sets = build_sets()

    # --- load session ---
    # Pin 6 intra-op threads (plateau on this 6-core box; grabbing 12 hyperthreads
    # both skews latency and inflates arenas). AGENTS.md box notes.
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(os.path.join(args.model_dir, args.onnx), so, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000

    head = Head(args.model_dir)

    ATTENTION_UNITS = 1_000_000  # egr's default EGR_ATTENTION_UNITS budget

    def score_batch(queries, texts):
        """Attention-budget batching, same guard egr uses: sort rows by length,
        sub-batch so rows x max_len^2 <= 1e6. A padded 28x700 batch would be
        ~14x over budget (28x700^2 = 13.7M) and OOMed this box on the first run."""
        enc = None
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
        enc = tok.encode_batch(list(zip(queries, texts)))
        order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids))
        n_batches = 0
        scores = np.zeros(len(enc), dtype=np.float32)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and (j - i + 1) * max(len(enc[k].ids) for k in order[i:j+1]) ** 2 <= ATTENTION_UNITS:
                j += 1
            rows = order[i:j]
            maxlen = max(len(enc[k].ids) for k in rows)
            ids = np.zeros((len(rows), maxlen), dtype=np.int64)
            mask = np.zeros((len(rows), maxlen), dtype=np.int64)
            for r, k in enumerate(rows):
                e = enc[k]
                ids[r, :len(e.ids)] = e.ids
                mask[r, :len(e.attention_mask)] = e.attention_mask
            lh = sess.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
            scores[rows] = head(lh)
            n_batches += 1
            i = j
        return scores, n_batches

    results = {"tag": args.tag, "model": args.model_dir, "onnx": args.onnx,
               "load_ms": load_ms, "timings": {}, "scores": {}, "ranks": {}, "n_tokens": {}}

    def run28(qi, shape):
        q, fpath, cands = sets[(qi, shape)]
        texts = [c[1] for c in cands]
        scores, nb = score_batch([q["query"]] * len(texts), texts)
        return q, cands, scores, nb

    if not args.skip_latency:
        import resource
        for shape in ("chunk", "slice"):
            # token length info + sub-batch count
            q, fpath, cands = sets[(0, shape)]
            ids, _ = encode(args.model_dir, [q["query"]] * 28, [c[1] for c in cands])
            results["n_tokens"][shape] = int(ids.shape[1])
            _, _, _, nb = run28(0, shape)
            results["timings"][shape] = {"sub_batches_28": nb}
            # warmup + 3 reps on 3 different queries (max over queries = worst case)
            per_query = {qi: [] for qi in range(3)}
            for qi in range(3):
                run28(qi, shape)  # warmup
                for rep in range(3):
                    t0 = time.perf_counter()
                    run28(qi, shape)
                    per_query[qi].append((time.perf_counter() - t0) * 1000)
            allv = [v for qs in per_query.values() for v in qs]
            results["timings"][shape].update({
                "per_query_ms": {str(qi): [round(v, 1) for v in vs] for qi, vs in per_query.items()},
                "min_ms": round(min(allv), 1), "median_ms": round(float(np.median(allv)), 1),
            })
            # single pair (batch of 1), correct chunk from query 0
            q, fpath, cands = sets[(0, shape)]
            score_batch([q["query"]], [cands[0][1]])  # warmup
            single = []
            for _ in range(3):
                t0 = time.perf_counter()
                s = score_batch([q["query"]], [cands[0][1]])
                single.append((time.perf_counter() - t0) * 1000)
            results["timings"][shape]["single_pair_ms"] = {"min": round(min(single), 1), "median": round(float(np.median(single)), 1)}
            results["scores"][f"{shape}_q0"] = [round(float(x), 4) for x in run28(0, shape)[2]]
        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        results["peak_rss_mb"] = round(peak_kb / 1024, 1)

    # --- spot-check + fidelity scores: all 8 queries, both shapes ---
    for qi in range(8):
        for shape in ("chunk", "slice"):
            q, cands, scores, _ = run28(qi, shape)
            order = np.argsort(-scores)
            rank = int(np.where(order == [i for i, c in enumerate(cands) if c[0] == "correct"][0])[0][0]) + 1
            results["ranks"][f"q{qi}_{shape}"] = {
                "rank": rank, "query": q["query"][:60],
                "correct_score": round(float(scores[[i for i, c in enumerate(cands) if c[0] == "correct"][0]]), 3),
                "best_distractor": round(float(max(s for i, s in enumerate(scores) if cands[i][0] != "correct")), 3),
            }
            results["scores"][f"{shape}_q{qi}"] = np.asarray(scores, dtype=np.float64)

    os.makedirs(os.path.join(PROBE, "results"), exist_ok=True)
    np.save(os.path.join(PROBE, "results", f"scores_{args.tag}.npy"), np.array([0]))  # placeholder, real save below
    with open(os.path.join(PROBE, "results", f"results_{args.tag}.json"), "w") as f:
        json.dump({k: v for k, v in results.items() if k != "scores"}, f, indent=1)
    np.savez(os.path.join(PROBE, "results", f"scores_{args.tag}.npz"),
             **{k: v for k, v in results["scores"].items()})
    print(json.dumps({k: v for k, v in results.items() if k not in ("scores", "ranks")}, indent=1))
    print("ranks:", json.dumps({k: v["rank"] for k, v in results["ranks"].items()}))

if __name__ == "__main__":
    main()
