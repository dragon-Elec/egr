#!/usr/bin/env python3
"""ORT reference embeddings for the burn-vs-ORT numerics gate.

Runs ONE onnxruntime session per process (house rule: never two runtimes in one
process on this box). Model path, input texts and output path come from argv so
the same script produces both references:

  * model.onnx            -> fp32 reference  (the numerics gate)
  * model_quantized.onnx  -> int8 reference  (the shipped-path baseline)

The embedding is mean-pooled over the attention mask and L2-normalized, which is
what the sentence-transformers modules.json (Pooling -> Normalize) prescribe.
"""
import sys
import json
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

def main() -> int:
    if len(sys.argv) != 4:
        print("usage: ort_ref.py <model.onnx> <texts.txt> <out.json>", file=sys.stderr)
        return 2
    model_path, texts_path, out_path = sys.argv[1:]

    tok = Tokenizer.from_file(
        "/media/ray/data/maintainance/basic-RE/egr/models/embeddinggemma-2/tokenizer.json"
    )
    texts = [l.rstrip("\n") for l in open(texts_path) if l.strip()]
    if not texts:
        print("no texts", file=sys.stderr)
        return 2

    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    # ROOT-CAUSED 2026-11-16: leaving the CPU arena ON is what took this box to
    # 4 GB and two OOM kills. Measured, same session, 32x160 repeated:
    #   arena ON : RSS 1176 MB after run 1, 2134 MB after run 2, flat after that
    #   arena OFF: RSS  240 MB steady, VmHWM 1148 MB (transient only)
    # The arena retains its doubling for the process lifetime; a benchmark sweep
    # is exactly the shape-churn pattern that fills it. Off is the honest choice
    # here AND it matches egr's own note in src/embedder.rs that arena shrinkage
    # is off for query-sized runs.
    so.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
    input_names = {i.name for i in sess.get_inputs()}
    print(f"[ort] model={model_path}", file=sys.stderr)
    print(f"[ort] inputs={sorted(input_names)}", file=sys.stderr)

    out = []
    for t in texts:
        # tokenizers >=0.23: the second positional arg is `pair`, not
        # `add_special_tokens`. Keep it keyword to stay version-proof; the
        # tokenizer.json post_processor already inserts <bos>/<eos>.
        enc = tok.encode(t, add_special_tokens=True)
        # tokenizers 0.22 exposes get_ids(); 0.23 replaced it with the `ids`
        # attribute. The venv here is 0.23.3 while the Rust crate is 0.22.2, so
        # accept whichever this interpreter has rather than pinning one.
        ids_list = enc.ids if hasattr(enc, "ids") else enc.get_ids()
        ids = np.array([ids_list], dtype=np.int64)
        mask = np.ones_like(ids)
        feed = {"input_ids": ids, "attention_mask": mask}
        # The multimodal inputs are optional for text-only use; only supply them
        # if the graph genuinely requires them.
        for name, shape in (("image_features", [0, 512]), ("video_features", [0, 512]),
                            ("audio_features", [0, 512])):
            if name in input_names:
                feed[name] = np.zeros(shape, dtype=np.float32)
        res = sess.run(None, feed)
        names = [o.name for o in sess.get_outputs()]
        got = dict(zip(names, res))
        if "sentence_embedding" in got:
            v = got["sentence_embedding"][0]
        else:
            h = got["last_hidden_state"][0]
            v = h.mean(axis=0)
        v = np.asarray(v, dtype=np.float64)
        v = v / np.linalg.norm(v)
        out.append(v.tolist())
        print(f"[ort] tok={ids.shape[1]} norm_ok", file=sys.stderr)

    json.dump({"embeddings": out}, open(out_path, "w"))
    print(f"[ort] wrote {len(out)} embeddings -> {out_path}", file=sys.stderr)
    return 0

if __name__ == "__main__":
    sys.exit(main())
