#!/usr/bin/env python
"""Two runtimes for the SAME bekko-a25m architecture, one class interface.

  BekkoORT : the committed gate path, imported unmodified from
             bench/bekko-embedding-v1/gate-results/bigate_lib.py (ORT 1.27,
             intra=6/inter=1, mean pool, L2, zero ceremony).
  BekkoOV  : the author's blessed fastest-CPU artifact,
             models/bekko-a25m/openvino/openvino_model.xml (OpenVINO IR),
             same tokenizer file, same truncation, same padding, same pooling.

Numerics fidelity is the whole point, so BekkoOV mirrors bigate_lib.Bekko.embed
line for line (pad -> sub_batches by EGR_ATTENTION_UNITS -> mean pool -> L2) and
differs only in the runtime call. Nothing here invents its own tokenization:
both use bigate_lib.pad / bigate_lib.sub_batches / bigate_lib.l2.

ONE runtime per process (AGENTS.md OOM rule). A caller picks a runtime and the
other is never imported.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GATE_RESULTS = os.path.join(os.path.dirname(HERE), "gate-results")
sys.path.insert(0, GATE_RESULTS)

from bigate_lib import EGR, MAX_TOK, l2, pad, sub_batches  # noqa: E402

OV_THREADS = 6          # 6 physical cores, same as ORT intra_op_num_threads=6
OV_XML = f"{EGR}/models/bekko-a25m/openvino/openvino_model.xml"
ONNX = f"{EGR}/models/bekko-a25m/model.onnx"
TOKENIZER = f"{EGR}/models/bekko-a25m/tokenizer.json"


def _tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOKENIZER)
    tok.enable_truncation(max_length=MAX_TOK)
    return tok


class BekkoOV:
    name = "bekko-ov"

    def __init__(self, threads=OV_THREADS):
        import openvino as ov
        import time
        self.tok = _tokenizer()
        t0 = time.time()
        model = ov.Core().read_model(OV_XML)
        self.comp = ov.Core().compile_model(
            model, "CPU",
            {ov.properties.inference_num_threads: threads,
             ov.properties.num_streams: 1,
             # the box has SMT on; ORT's intra=6 pins 6 threads, so pin OV too
             ov.properties.hint.enable_hyper_threading: False},
        )
        self.load_s = time.time() - t0
        self.threads = threads
        self._out = self.comp.output(0)

    # ceremony: EMPTY strings, identical to bigate_lib.Bekko
    def ceremony_query(self, q):
        return q

    def ceremony_doc(self, name, body):
        return body

    def embed(self, texts):
        toks = [self.tok.encode(t).ids for t in texts]
        out = [None] * len(toks)
        for rows in sub_batches([len(t) for t in toks]):
            ids, mask = pad([toks[k] for k in rows])
            lh = self.comp([ids, mask])[self._out]
            m = mask[..., None].astype(np.float32)
            pooled = (lh * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            pooled = l2(pooled)
            for r, k in enumerate(rows):
                out[k] = pooled[r]
        return np.array(out, dtype=np.float32)


def get(runtime, **kw):
    if runtime == "ov":
        return BekkoOV(**kw)
    if runtime == "ort":
        from bigate_lib import Bekko  # untouched committed class
        return Bekko()
    raise SystemExit(f"unknown runtime {runtime}")


def rss_mb():
    """Current RSS (not peak) so per-shape numbers are attributable."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024.0
    return -1.0


def peak_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
