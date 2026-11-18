"""Reference Qwen3 forward in numpy, from the same safetensors.

Third opinion for the burn-vs-ort gate: the gate says 0.937, and a 0.94 cosine
is a STRUCTURAL error, not precision. Two candidates remain — the burn port or
the int8 ONNX export — and only an independent f32 implementation from the same
weights can say which.

Deliberately literal: every line is a transcription of
`transformers/models/qwen3/modeling_qwen3.py` (main, fetched 2026-11-17). No
optimisation, no fusion, no caching. float64 internally so this is the
numerical ceiling, then reported as-is.

Usage: python3 qwen3_ref.py <gate.json> [--dump out.json]
"""
import json
import struct
import sys

import numpy as np

WEIGHTS = "/media/ray/data/scratch/f2llm-burn/model.safetensors"
TOK = "/media/ray/data/maintainance/basic-RE/egr/models/f2llm80/tokenizer.json"

HIDDEN = 320
LAYERS = 8
HEADS = 16
KV_HEADS = 8
HEAD_DIM = 128
INTER = 2048
EPS = 1e-6
THETA = 1_000_000.0


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def load(path):
    hdr, base = read_header(path)
    out = {}
    with open(path, "rb") as f:
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            b, e = meta["data_offsets"]
            f.seek(base + b)
            raw = f.read(e - b)
            if meta["dtype"] == "BF16":
                a = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = a.view(np.float32)
            elif meta["dtype"] == "F32":
                arr = np.frombuffer(raw, dtype="<f4")
            else:
                raise SystemExit(f"unsupported dtype {meta['dtype']} for {name}")
            out[name] = arr.reshape(meta["shape"]).astype(np.float64)
    return out


def rms(x, w):
    # Qwen3RMSNorm: variance in float32, eps inside, then scale by weight.
    var = (x.astype(np.float32) ** 2).mean(-1, keepdims=True)
    n = x / np.sqrt(var + EPS)
    return n * w


def rope_tables(seq):
    half = HEAD_DIM // 2
    inv = 1.0 / (THETA ** (np.arange(0, half, dtype=np.float64) * 2.0 / HEAD_DIM))
    pos = np.arange(seq, dtype=np.float64)
    freqs = pos[:, None] * inv[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb), np.sin(emb)


def rope(x, cos, sin):
    half = HEAD_DIM // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return x * cos + rot * sin


def softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)


def forward(w, ids):
    """ids: [1, seq] int array of REAL token ids (no padding)."""
    seq = ids.shape[1]
    h = w["embed_tokens.weight"][ids[0]].copy()          # no sqrt(hidden) scale
    cos, sin = rope_tables(seq)
    cos, sin = cos[None], sin[None]
    causal = np.triu(np.ones((seq, seq), dtype=bool), k=1)  # True = masked
    neg = np.where(causal, -np.inf, 0.0)
    group = HEADS // KV_HEADS
    for i in range(LAYERS):
        p = f"layers.{i}"
        res = h
        x = rms(h, w[f"{p}.input_layernorm.weight"])
        q = x @ w[f"{p}.self_attn.q_proj.weight"].T
        k = x @ w[f"{p}.self_attn.k_proj.weight"].T
        v = x @ w[f"{p}.self_attn.v_proj.weight"].T
        q = q.reshape(seq, HEADS, HEAD_DIM)
        k = k.reshape(seq, KV_HEADS, HEAD_DIM)
        v = v.reshape(seq, KV_HEADS, HEAD_DIM)
        q = rms(q, w[f"{p}.self_attn.q_norm.weight"])
        k = rms(k, w[f"{p}.self_attn.k_norm.weight"])
        # -> [heads, seq, head_dim]
        q = q.transpose(1, 0, 2)
        k = k.transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)
        q = rope(q, cos, sin)
        k = rope(k, cos, sin)
        # repeat_interleave each KV head `group` times
        k = np.repeat(k, group, axis=0)
        v = np.repeat(v, group, axis=0)
        scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(HEAD_DIM)
        scores = scores + neg[None]
        attn = softmax(scores) @ v                            # [heads, seq, d]
        attn = attn.transpose(1, 0, 2).reshape(seq, HEADS * HEAD_DIM)
        attn = attn @ w[f"{p}.self_attn.o_proj.weight"].T
        h = res + attn
        res = h
        x = rms(h, w[f"{p}.post_attention_layernorm.weight"])
        gate = x @ w[f"{p}.mlp.gate_proj.weight"].T
        gate = gate / (1.0 + np.exp(-gate))                   # silu
        up = x @ w[f"{p}.mlp.up_proj.weight"].T
        h = res + (gate * up) @ w[f"{p}.mlp.down_proj.weight"].T
    h = rms(h, w["norm.weight"])
    # 1_Pooling/config.json: pooling_mode_lasttoken -> LAST REAL token.
    v = h[-1]
    return v / np.linalg.norm(v)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    gate = json.load(open(sys.argv[1]))
    w = load(WEIGHTS)
    print(f"loaded {len(w)} tensors")
    rows = []
    for i, text in enumerate(gate["texts"]):
        # Token ids come FROM egr: a second tokenizer implementation in python
        # would make this comparison a tokenizer test, not a forward test.
        ids = np.array([gate["ids"][i]], dtype=np.int64)
        ref = forward(w, ids)
        c_ort = cosine(ref, np.array(gate["ort"][i]))
        c_burn = cosine(ref, np.array(gate["burn"][i]))
        rows.append((i, len(gate["ids"][i]), c_ort, c_burn))
        print(f"text {i:>2} ({len(gate['ids'][i]):>4} tok): ref-vs-ort {c_ort:.6f}  "
              f"ref-vs-burn {c_burn:.6f}")
    print("\nmin ref-vs-ort : %.6f" % min(r[2] for r in rows))
    print("min ref-vs-burn: %.6f" % min(r[3] for r in rows))


if __name__ == "__main__":
    main()
