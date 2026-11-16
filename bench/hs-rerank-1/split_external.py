#!/usr/bin/env python
"""hs1 external-data split + byte-identical verification.

Splits the single-file hs-rerank-1 ONNX (160,582,339 B, all 56 initializers
embedded) into the ORT external-data form the egr gemma artifact already uses
(`model.onnx` small graph + `model.onnx.data` weights blob).  The lever this
feeds: ORT mmaps a `.onnx` + `.onnx_data` pair, so the weights live in page
cache and are shared across processes instead of being malloc'd per session
(memory id #3135).

Verification is not "it loaded": both the source and the split variant are run
in the SAME process over 3 fixed tokenized pairs and the logits must be
bit-identical (max-abs-diff == 0), otherwise the split changed the graph.

Usage:
  python split_external.py split  <src.onnx> <out_dir> [data_name]
  python split_external.py verify <a.onnx> <b.onnx> <pairs.json>
"""
import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx.external_data_helper import convert_model_to_external_data


def split(src: str, out_dir: str, data_name: str = "model.onnx.data") -> None:
    m = onnx.load(src, load_external_data=False)
    # Keep tiny initializers (shapes, small biases) embedded; move the rest.
    convert_model_to_external_data(
        m,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
    )
    onnx.save_model(m, f"{out_dir}/model.onnx", save_as_external_data=False)
    # `convert_model_to_external_data` set every >threshold tensor's data_location
    # to EXTERNAL; save_model writes the blob named in `location`. Confirm counts.
    n_ext = sum(1 for t in m.graph.initializer if t.external_data)
    print(f"split: {n_ext}/{len(m.graph.initializer)} initializers external -> {data_name}")


def _session(path: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def verify(a: str, b: str, pairs_path: str) -> int:
    pairs = json.load(open(pairs_path))
    sa, sb = _session(a), _session(b)
    worst = 0.0
    for i, (ids, mask) in enumerate(pairs):
        ids = np.array([ids], dtype=np.int64)
        mask = np.array([mask], dtype=np.int64)
        la = sa.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        lb = sb.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        d = float(np.max(np.abs(la - lb)))
        worst = max(worst, d)
        print(f"pair {i}: logits {float(la[0,0]):.6f} vs {float(lb[0,0]):.6f}  max_abs_diff {d:.3e}")
    print(f"WORST max-abs-diff = {worst:.3e}  => {'BYTE-IDENTICAL' if worst == 0.0 else 'DIVERGED'}")
    return 0 if worst == 0.0 else 1


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "split":
        split(sys.argv[2], sys.argv[3], *sys.argv[4:5])
    elif cmd == "verify":
        sys.exit(verify(sys.argv[2], sys.argv[3], sys.argv[4]))
    else:
        sys.exit(f"unknown command {cmd}")
