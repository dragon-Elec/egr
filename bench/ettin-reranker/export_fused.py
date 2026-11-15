#!/usr/bin/env python3
"""Fuse ettin-17m's score head onto the backbone ONNX via graph surgery.

The shipped `models/ettin-17m/model.onnx` is BACKBONE-ONLY:
  input_ids, attention_mask -> last_hidden_state [B, S, 256].
The reranker score lives in the sentence-transformers head (safetensors), applied
in numpy by bench/ettin-reranker/rerank_run.py:
  CLS pool -> Dense(256->256, NO bias, exact GELU) -> LayerNorm(eps 1e-5, w,b)
          -> Dense(256->1, bias) -> score

This script appends that head to the graph (opset 18 has no Gelu op, so GELU is
decomposed as 0.5*x*(1+Erf(x/sqrt(2))), exactly matching torch nn.GELU default
approximate='none' and the numpy head in rerank_run.py).

Output: fused ONNX whose single output is `score` [B, 1].
Verified in-process against the numpy head on 3 pairs (max abs diff < 1e-4 req).

Usage:
  export_fused.py --model models/ettin-17m --out /tmp/opencode/ettin-17m-fused.onnx
"""
import argparse
import json
import math
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def read_safetensors(path):
    raw = open(path, "rb").read()
    n = int.from_bytes(raw[:8], "little")
    hdr = json.loads(raw[8 : 8 + n])
    out = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        b0, b1 = meta["data_offsets"]
        out[k] = np.frombuffer(raw[8 + n + b0 : 8 + n + b1], dtype="<f4").reshape(meta["shape"])
    return out


def load_head(model_dir):
    d2 = read_safetensors(f"{model_dir}/2_Dense_model.safetensors")["linear.weight"]  # (256,256)
    ln = read_safetensors(f"{model_dir}/3_LayerNorm_model.safetensors")
    d4 = read_safetensors(f"{model_dir}/4_Dense_model.safetensors")
    return d2, ln["norm.weight"], ln["norm.bias"], d4["linear.weight"], d4["linear.bias"]


def numpy_head(lh, params):
    """Reference head: CLS pool -> linear -> exact GELU -> LayerNorm -> linear.

    NOTE: bench/ettin-reranker/rerank_run.py's inline head is subtly different:
    `x * 0.5 * (1+erf(...)) @ d2.T` binds `*` and `@` at equal precedence, so it
    applies GELU BEFORE the projection (`gelu(x) @ d2.T`) instead of after
    (`gelu(x @ d2.T)`). The sentence-transformers Dense module is linear-then-
    GELU, so the architecture (and this reference) is the latter.
    """
    d2, ln_w, ln_b, w4, b4 = params
    x = lh[:, 0, :]
    h = x @ d2.T
    erf = np.vectorize(math.erf)
    h = h * 0.5 * (1.0 + erf(h / np.sqrt(2.0)))
    h = (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5)
    h = h * ln_w + ln_b
    return (h @ w4.T + b4).ravel()


def fuse(model_dir, out_path, opset=18):
    m = onnx.load(f"{model_dir}/model.onnx")
    g = m.graph
    d2, ln_w, ln_b, w4, b4 = load_head(model_dir)

    # MatMul wants (in, out) = transpose of torch linear.weight (out, in)
    inits = [
        numpy_helper.from_array(np.ascontiguousarray(d2.T.astype(np.float32)), "fuse_d2_wT"),
        numpy_helper.from_array(np.ascontiguousarray(ln_w.astype(np.float32)), "fuse_ln_scale"),
        numpy_helper.from_array(np.ascontiguousarray(ln_b.astype(np.float32)), "fuse_ln_bias"),
        numpy_helper.from_array(np.ascontiguousarray(w4.T.astype(np.float32)), "fuse_w4_wT"),
        numpy_helper.from_array(np.ascontiguousarray(b4.astype(np.float32)), "fuse_b4_b"),
    ]
    # 1/sqrt(2) and 0.5 as scalar constants for the exact GELU decomposition
    inits += [
        numpy_helper.from_array(np.array([0.5], dtype=np.float32), "fuse_half"),
        # GELU uses erf(x/sqrt(2)); multiply by 1/sqrt(2) (NOT divide by it)
        numpy_helper.from_array(np.array([0.7071067811865476], dtype=np.float32), "fuse_inv_sqrt2"),
        numpy_helper.from_array(np.array([1.0], dtype=np.float32), "fuse_one"),
    ]
    g.initializer.extend(inits)

    def N(op, inputs, outputs, **attrs):
        return helper.make_node(op, inputs, outputs, **attrs)

    nodes = [
        # CLS pool: last_hidden_state[:, 0, :] -> [B, 256]
        N("Gather", ["last_hidden_state", "fuse_cls_idx"], ["fuse_cls3d"], axis=1),
    ]
    # need an int64 index initializer
    g.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), "fuse_cls_idx"))
    nodes += [
        N("Reshape", ["fuse_cls3d", "fuse_flat2"], ["fuse_cls"]),  # [B,256]
        N("MatMul", ["fuse_cls", "fuse_d2_wT"], ["fuse_h1"]),
        # exact GELU: 0.5*x*(1+erf(x/sqrt2)) = 0.5*x*(1+erf(x*1/sqrt2))
        N("Mul", ["fuse_h1", "fuse_inv_sqrt2"], ["fuse_g_scaled"]),
        N("Erf", ["fuse_g_scaled"], ["fuse_g_erf"]),
        N("Add", ["fuse_g_erf", "fuse_one"], ["fuse_g_add"]),
        N("Mul", ["fuse_h1", "fuse_half"], ["fuse_g_half"]),
        N("Mul", ["fuse_g_half", "fuse_g_add"], ["fuse_gelu"]),
        # LayerNorm(scale, bias), eps=1e-5 (numpy head uses +1e-5)
        N("LayerNormalization", ["fuse_gelu", "fuse_ln_scale", "fuse_ln_bias"], ["fuse_ln"],
          axis=-1, epsilon=1e-5),
        N("MatMul", ["fuse_ln", "fuse_w4_wT"], ["fuse_h2"]),
        N("Add", ["fuse_h2", "fuse_b4_b"], ["fuse_score"]),
    ]
    g.node.extend(nodes)
    # Reshape shape helper init: we need it as initializer (make_node refs it)
    g.initializer.append(numpy_helper.from_array(np.array([-1, 256], dtype=np.int64), "fuse_flat2"))

    # single output: score [B,1]
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("fuse_score", TensorProto.FLOAT, ["batch", 1])])

    onnx.checker.check_model(m)
    onnx.save(m, out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/ettin-17m")
    ap.add_argument("--out", default="/tmp/opencode/ettin-17m-fused.onnx")
    args = ap.parse_args()

    params = load_head(args.model)
    out = fuse(args.model, args.out)
    size = os.path.getsize(out)
    print(f"fused onnx written: {out} ({size/1e6:.2f} MB)")

    # ---- verify against the numpy head on the real backbone output ----
    import onnxruntime as ort
    from tokenizers import Tokenizer

    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    base = ort.InferenceSession(f"{args.model}/model.onnx", so, providers=["CPUExecutionProvider"])
    fused = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(f"{args.model}/tokenizer.json")

    pairs = [
        ("write a function that reverses a linked list",
         "def reverse(head):\n    prev=None\n    while head:\n        nxt=head.next\n        head.next=prev\n        prev=head\n        head=nxt\n    return prev"),
        ("compute the maximum subarray sum in an array of integers",
         "for (int i=0;i<n;i++){ if(arr[i]>0) sum+=arr[i]; }"),
        ("how do I parse a json file in python",
         "import json\nwith open('a.json') as f:\n    d = json.load(f)"),
    ]
    enc = tok.encode_batch([(q, d) for q, d in pairs])
    maxlen = max(len(e.ids) for e in enc)
    ids = np.zeros((len(enc), maxlen), dtype=np.int64)
    mask = np.zeros((len(enc), maxlen), dtype=np.int64)
    for r, e in enumerate(enc):
        ids[r, : len(e.ids)] = e.ids
        mask[r, : len(e.attention_mask)] = e.attention_mask
    lh = base.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
    ref = numpy_head(lh, params)
    fused_score = fused.run(["fuse_score"], {"input_ids": ids, "attention_mask": mask})[0].ravel()
    print("numpy head :", ref)
    print("fused onnx :", fused_score)
    maxdiff = float(np.max(np.abs(ref - fused_score)))
    print(f"max abs diff = {maxdiff:.3e}  ({'PASS' if maxdiff < 1e-4 else 'FAIL'} < 1e-4)")
    return 0 if maxdiff < 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
