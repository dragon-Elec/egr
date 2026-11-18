#!/usr/bin/env python3
"""Potion static model as pure numpy (no ORT), for the window-locator probe.

WHY not ORT: ORT cannot expose per-token tensors — `inference_session.cc:3139`
gates output names on those declared in `graph.output`, and `run`,
`io_binding` and `run_with_ort_values` all reject undeclared names. To score 4
overlapping windows per candidate we would need either one ORT call per window
or the embedding table itself. The table is 63,457 x 256 uint8 = 16 MB, it is
already inside `model_int8.onnx`, and a ~40-line protobuf walk pulls it out.

Inference math (reference implementation, MinishLab/model2vec
`model.py:_encode_batch`):
    ids = [t for t in tokenize(text) if t != unk_id]   # unknown tokens DROPPED
    out = table[ids].mean(axis=0)
    out /= (norm(out) + 1e-32)
No attention mask (the reference buckets by exact token count, never pads), no
special tokens (add_special_tokens=False). Verified against ORT's pooled output
at cosine 1.000000000 / maxabs 5.96e-08 — see verify_against_ort().
"""
import numpy as np

# Third-party dynamic-int8 export of potion-code-16M-v2: three initializers.
DEQUANT_SCALE = np.float32(0.04673713)
DEQUANT_ZERO = 126
UNK_ID = 1  # WordPiece [UNK]; BertNormalizer lowercases, so case is moot.


# --------------------------------------------------------------------------
# Minimal protobuf walk: ONNX ModelProto -> graph(7) -> initializer(5) list.
# Only what we need: TensorProto { dims=1, data_type=2, name=8, raw_data=9 }.
# --------------------------------------------------------------------------
def _varint(buf, i):
    """Return (value, next_index) for a base-128 varint at buf[i]."""
    shift = 0
    val = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, i
        shift += 7


def _fields(buf, start, end):
    """Yield (field_number, wire_type, payload_or_value) for one message."""
    i = start
    while i < end:
        key, i = _varint(buf, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
            yield fn, wt, v
        elif wt == 2:
            ln, i = _varint(buf, i)
            yield fn, wt, buf[i:i + ln]
            i += ln
        elif wt == 5:
            yield fn, wt, buf[i:i + 4]
            i += 4
        elif wt == 1:
            yield fn, wt, buf[i:i + 8]
            i += 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wt} (field {fn})")


_ONNX_DT = {1: ("<f4", 4), 6: ("<i4", 4), 7: ("<i8", 8), 2: ("<u1", 1), 11: ("<f8", 8)}


def onnx_initializers(path):
    """{name: (dims, np_array)} for every initializer in an ONNX file."""
    raw = open(path, "rb").read()
    graph = None
    for fn, wt, val in _fields(raw, 0, len(raw)):
        if fn == 7 and wt == 2:  # ModelProto.graph
            graph = val
            break
    if graph is None:
        raise ValueError(f"{path}: no graph field — not an ONNX ModelProto?")
    out = {}
    for fn, wt, t in _fields(graph, 0, len(graph)):
        if fn != 5 or wt != 2:  # GraphProto.initializer
            continue
        dims, dtype, name, raw_data, float_data = [], None, None, None, None
        for tf, tw, tv in _fields(t, 0, len(t)):
            if tf == 1 and tw == 0:      # dims
                dims.append(tv)
            elif tf == 1 and tw == 2:    # packed dims
                i = 0
                while i < len(tv):
                    v, i = _varint(tv, i)
                    dims.append(v)
            elif tf == 2 and tw == 0:    # data_type
                dtype = tv
            elif tf == 8 and tw == 2:    # name
                name = bytes(tv).decode()
            elif tf == 9 and tw == 2:    # raw_data
                raw_data = bytes(tv)
            elif tf == 4 and tw == 2:    # float_data (packed)
                float_data = bytes(tv)
            elif tf == 4 and tw == 5:    # float_data (single)
                float_data = bytes(tv)
            elif tf == 5 and tw == 2:    # int32_data (packed) — int32 tensors
                raw_data = bytes(tv)
            elif tf == 5 and tw == 0:    # int32_data (single)
                raw_data = int(tv).to_bytes(4, "little", signed=True)
        if dtype is None or name is None:
            continue
        if dtype not in _ONNX_DT:
            raise ValueError(f"initializer {name}: unsupported data_type {dtype}")
        np_dt, esz = _ONNX_DT[dtype]
        n = 1
        for d in dims:
            n *= d
        if raw_data is not None:
            arr = np.frombuffer(raw_data, dtype=np_dt)[:n]
        elif float_data is not None:
            arr = np.frombuffer(float_data, dtype=np_dt)[:n]
        else:
            raise ValueError(f"initializer {name}: no data field")
        out[name] = (tuple(dims), arr.reshape(tuple(dims) if dims else ()))
    return out


class PotionStatic:
    """Table-lookup mean-pool scorer. One 16 MB table, no ONNX session."""

    def __init__(self, model_path, tok_path):
        from tokenizers import Tokenizer

        init = onnx_initializers(model_path)
        names = sorted(init)
        if names != ["embedding_quantized", "embedding_scale", "embedding_zero_point"]:
            raise ValueError(
                f"{model_path}: expected the 3-initializer dynamic-int8 export, "
                f"got {names}"
            )
        dims, q = init["embedding_quantized"]
        self.dims, self.q = dims, q
        scale = float(init["embedding_scale"][1])
        zero = int(init["embedding_zero_point"][1])
        if abs(scale - float(DEQUANT_SCALE)) > 1e-9 or zero != DEQUANT_ZERO:
            raise ValueError(
                f"dequant constants drifted: scale={scale} zero={zero} "
                f"(expected {float(DEQUANT_SCALE)} / {DEQUANT_ZERO}) — the "
                "artifact is not the one this probe measured"
            )
        # (q - zero) * scale, float32: 63k x 256 = 65 MB f32. Fine, and it makes
        # every window score a single gather + mean.
        self.table = (q.reshape(dims[0], dims[1]).astype(np.float32) - zero) * scale
        self.tok = Tokenizer.from_file(tok_path)
        # MANDATORY: the shipped tokenizer config sets truncation.max_length=512
        # and most chunks exceed it — this silently hid ~28% of corpus tokens in
        # an earlier lane. The graph accepts any length; so must we.
        self.tok.no_truncation()
        self.tok.no_padding()
        # No special tokens: `tok_onnx.json`'s post_processor is a
        # TemplateProcessing whose special_tokens map is EMPTY and whose single
        # sequence template is `[Sequence(id=A)]` — it inserts nothing, so
        # add_special_tokens is a no-op here. Verified: encode(q) and
        # encode(q, add_special_tokens=False) return identical ids. Passing the
        # flag explicitly anyway keeps that true if the artifact is re-exported.

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts):
        return [
            e.ids
            for e in self.tok.encode_batch(list(texts), add_special_tokens=False)
        ]

    def embed_ids(self, ids):
        """Mean of the (unk-filtered) token rows, L2-normalized — model2vec's math."""
        known = [t for t in ids if t != UNK_ID]
        if not known:
            return np.zeros(self.dims[1], dtype=np.float32)
        v = self.table[known].mean(axis=0)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def embed_batch_ids(self, batch_ids):
        if not batch_ids:
            return np.zeros((0, self.dims[1]), dtype=np.float32)
        return np.vstack([self.embed_ids(ids) for ids in batch_ids])

    # ---- windowing -------------------------------------------------------
    def windows(self, body, slice_words=110, offsets=(0, 90, 180, 270)):
        """Overlapping 110-word windows at the given word offsets.

        Short chunks yield ONE window (the whole body): windowing can only help
        where there is text past the slice, and inventing windows over 3 words
        would only add noise to the locator.
        """
        words = body.split()
        if len(words) <= slice_words:
            return [" ".join(words)] if words else [""]
        out = []
        for off in offsets:
            if off >= len(words):
                break
            out.append(" ".join(words[off:off + slice_words]))
        return out

    def score_windows(self, query_vec, bodies, slice_words=110):
        """(best_score, best_offset_index, n_windows) per body."""
        all_windows, owner = [], []
        for bi, body in enumerate(bodies):
            for wi, w in enumerate(self.windows(body, slice_words)):
                all_windows.append(w)
                owner.append((bi, wi))
        if not all_windows:
            return []
        vecs = self.embed_batch_ids(self.encode_batch(all_windows))
        sims = vecs @ query_vec
        best = {}
        for (bi, wi), s in zip(owner, sims):
            cur = best.get(bi)
            if cur is None or s > cur[0]:  # strict > : earliest window wins ties
                best[bi] = (float(s), wi)
        nw = {}
        for bi, wi in owner:
            nw[bi] = nw.get(bi, 0) + 1
        return [(best[bi][0], best[bi][1], nw[bi]) for bi in range(len(bodies))]


def verify_against_ort(model_path, tok_path, texts):
    """Sanity: numpy mean-pool must equal ORT's in-graph pooled output.

    Kept in the repo as the artifact gate for this probe: if the export or the
    dequant constants ever change, arm B is scoring a different model than the
    one `egr quick` uses, and every number below is void.
    """
    import onnxruntime as ort

    ps = PotionStatic(model_path, tok_path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    ids_batch = ps.encode_batch(texts)
    maxlen = max(len(x) for x in ids_batch)
    ids = np.zeros((len(texts), maxlen), dtype=np.int64)
    mask = np.zeros((len(texts), maxlen), dtype=np.int64)
    for r, row in enumerate(ids_batch):
        ids[r, :len(row)] = row
        mask[r, :len(row)] = 1
    ref = np.asarray(
        sess.run(["embeddings"], {"input_ids": ids, "attention_mask": mask})[0],
        dtype=np.float32,
    )
    mine = ps.embed_batch_ids(ids_batch)
    cos = []
    for a, b in zip(mine, ref):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        cos.append(float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0)
    maxabs = float(np.max(np.abs(mine - ref)))
    return {"min_cos": min(cos), "max_cos": max(cos), "max_abs_diff": maxabs}


if __name__ == "__main__":
    import sys

    egr = "/media/ray/data/maintainance/basic-RE/egr"
    model = f"{egr}/models/potion/model_int8.onnx"
    tok = f"{egr}/models/potion/tok_onnx.json"
    texts = [
        "swapping a temporary ticket for permanent keys",
        "// OAuth device flow: the client proves ownership of an account, then "
        "redeems a short-lived grant for long-lived credentials.",
        "x",
    ]
    r = verify_against_ort(model, tok, texts)
    print("numpy vs ORT:", r)
    sys.exit(0 if r["min_cos"] > 0.999999 else 1)
