#!/usr/bin/env python3
"""ORT baseline latency at the same shapes the burn probe uses.

This exists so the comparison table is measured rather than quoted: the brief
cites "~800 tok/s, ~440-500 MB" for the ORT gemma path, and a fair comparison
needs the same batch shapes and the same box state in the same session.

RSS is sampled from /proc/self/status around the runs; VmHWM is the peak, which
is what a resident-footprint claim should rest on.
"""
import sys
import time
import numpy as np
import onnxruntime as ort


def mem_mb():
    rss = hwm = 0.0
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            rss = int(line.split()[1]) / 1024.0
        elif line.startswith("VmHWM:"):
            hwm = int(line.split()[1]) / 1024.0
    return rss, hwm


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else (
        "/media/ray/data/maintainance/basic-RE/egr/models/embeddinggemma-2/model_quantized.onnx"
    )
    shapes = [(32, 160), (32, 700), (8, 700)]
    if len(sys.argv) > 2:
        shapes = []
        for s in sys.argv[2:]:
            a, b = s.split("x")
            shapes.append((int(a), int(b)))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    # ROOT-CAUSED 2026-11-16. This exact sweep OOM-killed the box twice at
    # 3.9-4.08 GB anon RSS (19:28:53, 19:38:59). Cause: the CPU memory arena is
    # ON by default and never gives blocks back. Measured on this model:
    #   32x160 x1 -> RSS 1176 MB; x2 -> 2134 MB; flat thereafter (arena kept the
    #   doubling). Turning the arena off: 240 MB steady, VmHWM 1148 MB.
    # The arena is NOT the whole story at long shapes: 32x700 still peaks >2.6 GB
    # with it off (activation buffers for 32 rows x 700 tokens are genuinely
    # that big). egr never issues that shape — its attention-unit budget
    # (EGR_ATTENTION_UNITS, default 1e6 in src/embedder.rs, cost = rows*max^2)
    # splits 700-token chunks into 2-row batches, because 32x700 costs 15.7M
    # units against a 1M cap. So the long-shape rows below are deliberately
    # labeled off-policy stress points, not an egr workload.
    so.enable_cpu_mem_arena = False
    rss0, _ = mem_mb()
    t0 = time.time()
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    load_s = time.time() - t0
    rss1, hwm1 = mem_mb()
    names = {i.name for i in sess.get_inputs()}
    print(f"[ort] model={model.split('/')[-1]}  load {load_s*1000:.0f} ms  "
          f"RSS {rss1:.0f} MB (+{rss1-rss0:.0f})  VmHWM {hwm1:.0f} MB", file=sys.stderr)

    def feed(rows, seq):
        ids = np.full((rows, seq), 100, dtype=np.int64)
        f = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        for name, shape in (("image_features", [0, 512]), ("video_features", [0, 512]),
                            ("audio_features", [0, 512])):
            if name in names:
                f[name] = np.zeros(shape, dtype=np.float32)
        return f

    for rows, seq in shapes:
        f = feed(rows, seq)
        # Honesty label: egr's shipped path (EGR_ATTENTION_UNITS=1e6, cost =
        # rows*max^2) would split anything above the cap into smaller batches.
        cost = rows * seq * seq
        policy = "egr-policy" if cost <= 1_000_000 else "OFF-POLICY stress (>1M units)"
        sess.run(None, f)  # warmup
        times = []
        for _ in range(3):
            t = time.time()
            sess.run(None, f)
            times.append(time.time() - t)
        times.sort()
        best = times[0]
        toks = rows * seq
        rss, hwm = mem_mb()
        print(f"[ort] {rows}x{seq}: best {best*1000:.1f} ms "
              f"({best*1e6/toks:.0f} us/tok, {toks/best:.0f} tok/s); "
              f"RSS {rss:.0f} MB, VmHWM {hwm:.0f} MB [{policy}, cost {cost:,}] "
              f"egr_rows={max(1, 1_000_000//(seq*seq))}", file=sys.stderr)

    rss, hwm = mem_mb()
    print(f"[ort] exit: RSS {rss:.0f} MB, VmHWM {hwm:.0f} MB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
