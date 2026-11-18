"""Is ORT's 0.94 gap explained by dynamic ACTIVATION quantization?

The per-channel weight-only simulation landed at 0.9992-0.9998 from the f32
reference, but ORT sits at 0.937. So either the reference (and the burn port,
which matches it at 1.000000) is wrong in the same way, or the ONNX graph
quantizes activations too — which `dynamic` in `quantize_dynamic` does by
default for MatMul.

This distinguishes those two: quantize activations dynamically per batch, per
tensor, exactly as onnxruntime's DynamicQuantizeLinear does (uint8, zero point),
and see whether the reference then AGREES with ORT. Agreement to ~0.999 would
mean the reference implements the true architecture and ORT is simply the lossy
arm — i.e. the burn port is right and the gate's premise ("ort is the golden
reference") is what is wrong.
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/media/ray/data/scratch/f2llm-burn")
import qwen3_ref as Q

HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM = 320, 8, 16, 8, 128
EPS = 1e-6


def dyn_u8(x):
    """onnxruntime DynamicQuantizeLinear: per-tensor scale to uint8 [0,255]."""
    lo = min(0.0, float(x.min()))
    hi = float(x.max())
    scale = (hi - lo) / 255.0
    if scale <= 0:
        return x.copy()
    zp = np.round(-lo / scale).clip(0, 255)
    q = np.clip(np.round(x / scale) + zp, 0, 255)
    return (q - zp) * scale


def wq(t):
    """Per-channel (output-channel) int8 weight, as the export does for MatMul."""
    scale = np.abs(t).max(axis=0, keepdims=True) / 127.0
    q = np.clip(np.round(t / np.maximum(scale, 1e-12)), -127, 127)
    return q * scale


def mm(x, w, dynamic):
    """x @ w.T with activations quantized when the graph does it."""
    if dynamic:
        x = dyn_u8(x)
    return x @ wq(w).T


def forward(w, ids, dynamic):
    seq = ids.shape[1]
    h = w["embed_tokens.weight"][ids[0]].copy()
    cos, sin = Q.rope_tables(seq)
    cos, sin = cos[None], sin[None]
    causal = np.triu(np.ones((seq, seq), dtype=bool), k=1)
    neg = np.where(causal, -np.inf, 0.0)
    group = HEADS // KV_HEADS
    for i in range(LAYERS):
        p = f"layers.{i}"
        res = h
        x = Q.rms(h, w[f"{p}.input_layernorm.weight"])
        q = mm(x, w[f"{p}.self_attn.q_proj.weight"], dynamic).reshape(seq, HEADS, HEAD_DIM)
        k = mm(x, w[f"{p}.self_attn.k_proj.weight"], dynamic).reshape(seq, KV_HEADS, HEAD_DIM)
        v = mm(x, w[f"{p}.self_attn.v_proj.weight"], dynamic).reshape(seq, KV_HEADS, HEAD_DIM)
        q = Q.rms(q, w[f"{p}.self_attn.q_norm.weight"]).transpose(1, 0, 2)
        k = Q.rms(k, w[f"{p}.self_attn.k_norm.weight"]).transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)
        q = Q.rope(q, cos, sin)
        k = Q.rope(k, cos, sin)
        k = np.repeat(k, group, axis=0)
        v = np.repeat(v, group, axis=0)
        scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(HEAD_DIM) + neg[None]
        attn = Q.softmax(scores) @ v
        attn = attn.transpose(1, 0, 2).reshape(seq, HEADS * HEAD_DIM)
        attn = mm(attn, w[f"{p}.self_attn.o_proj.weight"], dynamic)
        h = res + attn
        res = h
        x = Q.rms(h, w[f"{p}.post_attention_layernorm.weight"])
        gate = mm(x, w[f"{p}.mlp.gate_proj.weight"], dynamic)
        gate = gate / (1.0 + np.exp(-gate))
        up = mm(x, w[f"{p}.mlp.up_proj.weight"], dynamic)
        h = res + mm(gate * up, w[f"{p}.mlp.down_proj.weight"], dynamic)
    h = Q.rms(h, w["norm.weight"])
    v = h[-1]
    return v / np.linalg.norm(v)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    gate = json.load(open("/media/ray/data/scratch/f2llm-burn/gate.json"))
    w = Q.load(Q.WEIGHTS)
    rows = []
    for i, ids in enumerate(gate["ids"]):
        ids = np.array([ids], dtype=np.int64)
        ref = Q.forward(w, ids)
        dq = forward(w, ids, dynamic=True)
        rows.append(
            (
                i,
                len(gate["ids"][i]),
                cos(ref, np.array(gate["ort"][i])),
                cos(dq, np.array(gate["ort"][i])),
                cos(dq, ref),
            )
        )
        print(
            f"text {i:>2} ({len(gate['ids'][i]):>4} tok): "
            f"ort-vs-f32 {rows[-1][2]:.6f}  ort-vs-dynq {rows[-1][3]:.6f}  "
            f"dynq-vs-f32 {rows[-1][4]:.6f}"
        )
    print()
    print("min ort-vs-f32   : %.6f" % min(r[2] for r in rows))
    print("min ort-vs-dynq  : %.6f" % min(r[3] for r in rows))
    print("min dynq-vs-f32  : %.6f" % min(r[4] for r in rows))


if __name__ == "__main__":
    main()
