#!/usr/bin/env python3
"""Numpy reference forward for hs-rerank-1, gated against ORT logits.

WHY (SPEC §14.6: Python owns build-time tooling)
------------------------------------------------
A burn port is only worth writing if the architecture is understood exactly.
This file is the executable statement of that understanding: it reads the
F16 safetensors, runs ModernBertForSequenceClassification in numpy, and
compares its logits against ORT on the same token ids. If they disagree the
port would have been wrong in the same way, and we would find out after
debugging Rust instead of before.

It is also the F16-decode reference: `safetensors.rs` grows a real half
decode for the burn path, and this file is what proves the decode is right
(same seven pin values the Rust unit test asserts).

Architecture, from config.json + the artifact's own header + the ONNX graph:
  * 8 layers, hidden 384, 6 heads x head_dim 64, FFN 1152.
  * `Wqkv` [1152, 384] fused q/k/v, `Wi` [2304, 384] fused gate+up.
  * layer 0 has NO attn_norm (Identity); `embeddings.norm` plays that role.
  * full attention on layers 0, 3, 6; sliding window |q-k| <= 64 elsewhere
    (config `local_attention: 128` is the WIDTH; the graph's constant is 64).
  * `sans_pos`: no learned position table; RoPE theta 160000, head_dim 64,
    non-NeoX (rotate_half = cat(-x2, x1)), attention_scaling 1.0.
  * CLS pooling -> dense -> tanh-GELU -> norm -> classifier -> +bias.

Usage
-----
  python3 reference_forward.py <pairs.json> [--onnx model.onnx] [--st model.safetensors]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

HIDDEN = 384
LAYERS = 8
HEADS = 6
HEAD_DIM = 64
INTERMEDIATE = 1152
EPS = 1e-5
ROPE_THETA = 160000.0
# config.json: `local_attention: 128` is the window WIDTH; the ONNX divides it
# by 2 and compares `|q - k| <= 64`, which is what Constant_35 holds.
WINDOW = 128 // 2
GLOBAL_EVERY = 3  # config `global_attn_every_n_layers`


# ---------------------------------------------------------------------------
# F16 decode — mirrors `safetensors.rs::half_to_f32`, incl. subnormals
# ---------------------------------------------------------------------------


def half_to_f32(h: int) -> float:
    sign = (h >> 15) & 1
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        # Subnormal (or zero): value = mant * 2^-24
        val = mant * 2.0**-24
    elif exp == 0x1F:
        val = float("inf") if mant == 0 else float("nan")
    else:
        # Normal: rebias 15 -> 127, implicit leading 1
        val = (1.0 + mant / 1024.0) * 2.0 ** (exp - 15)
    return -val if sign else val


def decode_f16(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    sign = ((u16 >> 15) & 1).astype(np.uint32)
    exp = ((u16 >> 10) & 0x1F).astype(np.uint32)
    mant = (u16 & 0x3FF).astype(np.uint32)
    # Normals and inf/NaN are pure bit rearrangements; subnormals are NOT
    # (f16's 2^-24 base is not an f32 subnormal step), so that branch is
    # computed arithmetically and stays exact: mant <= 1023 needs 10 bits and
    # 2^-24 is a normal f32, so the product is representable.
    bits = np.where(
        exp == 0x1F,
        0x7F800000 | (mant << 13),                    # inf / NaN payload
        ((exp - 15 + 127) << 23) | (mant << 13),      # normal (exp never 0 here)
    ).astype(np.uint32) | (sign << 31)
    out = bits.view(np.float32).copy()
    sub = exp == 0
    if sub.any():
        out[sub] = (mant[sub] * np.float32(2.0**-24)).astype(np.float32)
        out[sub] = np.where(sign[sub] == 1, -out[sub], out[sub])
    return out


def verify_decode() -> None:
    """Seven pins: exponent rebias, subnormal path, inf/nan, signed zero."""
    pins = {
        0x3C00: 1.0,
        0xC000: -2.0,
        0x7BFF: 65504.0,
        0x0001: 5.960464477539063e-8,
        0x7C00: float("inf"),
        0x0000: 0.0,
    }
    for bits, want in pins.items():
        got = decode_f16(struct.pack("<H", bits))[0]
        assert got == want, f"f16 0x{bits:04X}: got {got!r} want {want!r}"
        # The scalar reference and the vectorised form must agree.
        assert float(half_to_f32(bits)) == got, f"scalar/vector disagree at 0x{bits:04X}"
    nan = decode_f16(struct.pack("<H", 0x7E00))[0]
    assert np.isnan(nan), f"0x7E00 must decode to NaN, got {nan!r}"
    # Round trip for a spread of finite values.
    probe = np.array([0.0, -0.0, 0.5, -1.5, 65504.0, 6.1e-5, 1e-7,
                      np.float16(3.14159)], dtype=np.float16)
    got = decode_f16(probe.tobytes())
    want = probe.astype(np.float32)
    assert np.array_equal(got, want, equal_nan=True), f"round trip: {got} != {want}"
    print("f16 decode: 7 pins + round trip OK")


# ---------------------------------------------------------------------------
# Safetensors
# ---------------------------------------------------------------------------


def load_safetensors(path: str) -> dict[str, np.ndarray]:
    with open(path, "rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len))
        blob = fh.read()
    out: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        begin, end = meta["data_offsets"]
        raw = blob[begin:end]
        shape = meta["shape"]
        if meta["dtype"] == "F16":
            arr = decode_f16(raw)
        elif meta["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        elif meta["dtype"] == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32).copy()
        else:
            raise SystemExit(f"{name}: unsupported dtype {meta['dtype']}")
        out[name] = arr.reshape(shape)
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def layernorm(x, w, eps=EPS):
    mu = x.mean(-1, keepdims=True, dtype=np.float32)
    var = ((x - mu) ** 2).mean(-1, keepdims=True, dtype=np.float32)
    return (x - mu) / np.sqrt(var + eps) * w


def gelu_tanh(x):
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


def rope_tables(seq: int) -> tuple[np.ndarray, np.ndarray]:
    half = HEAD_DIM // 2
    inv = 1.0 / (ROPE_THETA ** (np.arange(half, dtype=np.float64) * 2.0 / HEAD_DIM))
    pos = np.arange(seq, dtype=np.float64)
    freqs = np.outer(pos, inv)                      # [seq, half]
    emb = np.concatenate([freqs, freqs], axis=-1)   # [seq, head_dim]
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def rotate_half(x):
    x1 = x[..., : HEAD_DIM // 2]
    x2 = x[..., HEAD_DIM // 2 :]
    return np.concatenate([-x2, x1], axis=-1)


def apply_rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin


def attention_mask(seq: int, sliding: bool) -> np.ndarray:
    """[1, 1, seq, seq] additive: 0 allowed, -inf masked. Bidirectional."""
    q = np.arange(seq)[:, None]
    k = np.arange(seq)[None, :]
    if sliding:
        allowed = np.abs(q - k) <= WINDOW
    else:
        allowed = np.ones((seq, seq), dtype=bool)
    m = np.where(allowed, 0.0, -np.inf).astype(np.float32)
    return m[None, None]


def forward(w: dict[str, np.ndarray], ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """ids [b, s] int64, mask [b, s] (1 = real). Returns logits [b, 1]."""
    b, s = ids.shape
    x = w["model.embeddings.tok_embeddings.weight"][ids].astype(np.float32)
    h = layernorm(x, w["model.embeddings.norm.weight"].astype(np.float32))

    cos, sin = rope_tables(s)
    cos = cos[None, None]  # [1,1,s,d]
    sin = sin[None, None]

    pad = np.where(mask[:, None, None, :] > 0, 0.0, -np.inf).astype(np.float32)

    for i in range(LAYERS):
        sliding = (i % GLOBAL_EVERY) != 0
        # layer 0 has no attn_norm: embeddings.norm already normalised.
        a_in = h if i == 0 else layernorm(h, w[f"model.layers.{i}.attn_norm.weight"].astype(np.float32))

        qkv = a_in @ w[f"model.layers.{i}.attn.Wqkv.weight"].astype(np.float32).T
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(b, s, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        k = k.reshape(b, s, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        v = v.reshape(b, s, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(HEAD_DIM)
        scores = scores + attention_mask(s, sliding) + pad
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        ctx = (probs @ v).transpose(0, 2, 1, 3).reshape(b, s, HIDDEN)
        h = h + ctx @ w[f"model.layers.{i}.attn.Wo.weight"].astype(np.float32).T

        m_in = layernorm(h, w[f"model.layers.{i}.mlp_norm.weight"].astype(np.float32))
        gate_up = m_in @ w[f"model.layers.{i}.mlp.Wi.weight"].astype(np.float32).T
        gate, up = np.split(gate_up, 2, axis=-1)
        h = h + (gelu_tanh(gate) * up) @ w[f"model.layers.{i}.mlp.Wo.weight"].astype(np.float32).T

    h = layernorm(h, w["model.final_norm.weight"].astype(np.float32))
    cls = h[:, 0]
    d = cls @ w["head.dense.weight"].astype(np.float32).T
    d = layernorm(gelu_tanh(d), w["head.norm.weight"].astype(np.float32))
    logits = d @ w["classifier.weight"].astype(np.float32).T + w["classifier.bias"].astype(np.float32)
    return logits


# ---------------------------------------------------------------------------
# ORT side + gate
# ---------------------------------------------------------------------------


def ort_logits(onnx_path: str, id_rows, mask_rows, model_dir: str):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        os.path.join(model_dir, onnx_path), so, providers=["CPUExecutionProvider"])
    out = []
    for ids, mask in zip(id_rows, mask_rows):
        args = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.array([mask], dtype=np.int64),
        }
        out.append(float(sess.run(["logits"], args)[0].reshape(-1)[0]))
    return np.array(out, dtype=np.float32)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", help="[[ids, mask], ...] JSON")
    ap.add_argument("--model-dir", default="models/hs-rerank-1")
    ap.add_argument("--onnx", default="model.onnx")
    ap.add_argument("--st", default="model.safetensors")
    args = ap.parse_args()

    verify_decode()
    pairs = json.load(open(args.pairs))
    # Rows are RAGGED (each pair is its own real length, no padding): the
    # forward runs one row at a time, which is also how the scorer is called
    # for a candidate set.
    w = load_safetensors(os.path.join(args.model_dir, args.st))

    ref = []
    ora = ort_logits(args.onnx, [p[0] for p in pairs], [p[1] for p in pairs],
                     args.model_dir)
    for p in pairs:
        row_ids = np.array([p[0]], dtype=np.int64)
        row_mask = np.array([p[1]], dtype=np.int64)
        ref.append(forward(w, row_ids, row_mask)[0, 0])
    ref = np.array(ref, dtype=np.float32)

    print()
    print(f"{'pair':>4s} {'seq':>4s} {'numpy':>14s} {'ort':>14s} {'abs diff':>12s}")
    for i, p in enumerate(pairs):
        print(f"{i:>4d} {len(p[0]):>4d} {ref[i]:>14.7f} {ora[i]:>14.7f} "
              f"{abs(ref[i] - ora[i]):>12.3e}")

    c = cos(ref, ora)
    maxd = float(np.max(np.abs(ref - ora)))
    # Ranking agreement across the candidate set: the only property a judge's
    # consumer actually uses (see judge.rs: only ORDER is comparable).
    rank_ref = list(np.argsort(-ref))
    rank_ort = list(np.argsort(-ora))
    print()
    print(f"logit cosine           : {c:.9f}")
    print(f"max |logit difference| : {maxd:.3e}")
    print(f"ranking agreement      : {rank_ref == rank_ort} "
          f"{'EXACT' if rank_ref == rank_ort else f'{rank_ref} vs {rank_ort}'}")
    print(f"numpy ranking          : {rank_ref}")
    print(f"ort   ranking          : {rank_ort}")
    ok = c > 0.9999 and maxd < 2e-2 and rank_ref == rank_ort
    print(f"GATE: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
