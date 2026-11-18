#!/usr/bin/env python3
"""Second stage of the q8 RSS root cause: is the 2-4 GB a plateau or a leak?

Stage 1 (diag_ort.py) showed a single 32x160 run lands at 1190 MB RSS with the
CPU arena on, yet the killed processes sat at 3.9-4.08 GB and the predecessor's
bench sweep recorded 2133 MB after four runs of that same shape (warmup + 3
timed). Either the arena keeps growing per run, or the growth comes from
changing sequence lengths (real chunks vary, so each new seq length is a new
arena bucket) — those are different bugs with different fixes, so this script
separates them:

  repeat   N runs of the SAME shape    -> per-run growth with a stable shape
  varying  N runs with DIFFERENT seqs  -> growth caused by shape churn
  realistic the pattern egr actually issues: batch 32, seq from a real char
            budget spread, interleaved with single-query calls

SAFETY: same watchdog as stage 1; exits at RSS > DIAG_LIMIT_MB instead of
letting the kernel OOM-kill the box.
"""
import os
import sys
import threading
import time

import numpy as np
import onnxruntime as ort

LIMIT_MB = float(os.environ.get("DIAG_LIMIT_MB", "2600"))
ARENA = os.environ.get("DIAG_ARENA", "on") == "on"
THREADS = int(os.environ.get("DIAG_THREADS", "6"))
MODE = os.environ.get("DIAG_MODE", "repeat")
MODEL = os.environ.get(
    "DIAG_MODEL",
    "/media/ray/data/maintainance/basic-RE/egr/models/embeddinggemma-2/model_quantized.onnx",
)


def status():
    rss = hwm = 0.0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / 1024.0
    return rss, hwm


def watchdog():
    while True:
        rss, _ = status()
        if rss > LIMIT_MB:
            print(
                f"[grow] WATCHDOG: RSS {rss:.0f} MB > {LIMIT_MB:.0f} MB; exiting",
                file=sys.stderr,
                flush=True,
            )
            os._exit(97)
        time.sleep(0.05)


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.enable_cpu_mem_arena = ARENA
    sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    rss, _ = status()
    print(
        f"[grow] mode={MODE} arena={'on' if ARENA else 'OFF'} threads={THREADS} "
        f"after load RSS {rss:.0f} MB",
        file=sys.stderr,
        flush=True,
    )

    def run(rows, seq):
        ids = np.full((rows, seq), 100, dtype=np.int64)
        f = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        for name in ("image_features", "video_features", "audio_features"):
            if name in names:
                f[name] = np.zeros([0, 512], dtype=np.float32)
        t = time.time()
        sess.run(None, f)
        return (time.time() - t) * 1000.0

    if MODE == "mix":
        # Reproduces the predecessor's ort_bench.py sequence exactly: the 32x160
        # shape reaches its arena plateau first, then a longer shape we no longer
        # fit egr's attention budget allocates ON TOP of the retained blocks.
        # 2133 MB (32x160 plateau, measured) + 32x700's own peak is the ~4 GB the
        # two killed processes were sitting at. The last step here uses 8x700 so
        # the sum stays observable instead of OOM-killing the box a third time.
        plan = [(32, 160), (32, 160), (8, 700)]
    elif MODE == "shape":
        # One shape, repeated: isolates the arena's first-vs-second run jump at
        # the exact shape whose run killed the box (32x700, the third entry in
        # ort_bench.py's list — the predecessor's log died right after the
        # 32x160 line, so death happened inside 32x700).
        spec = os.environ.get("DIAG_SHAPE", "32x700")
        a, b = spec.split("x")
        plan = [(int(a), int(b))] * int(os.environ.get("DIAG_REPS", "3"))
    elif MODE == "repeat":
        plan = [(32, 160)] * 10
    elif MODE == "varying":
        # seq lengths a real chunk corpus produces at egr's 500..2000 char
        # budget, cycled so each new length forces a new arena shape
        plan = [(32, s) for s in (160, 320, 480, 700, 160, 320, 480, 700)]
    elif MODE == "realistic":
        # what egr issues: one query call, then index batches of 32; the query
        # call is seq~20-40, so shape churn between 40 and ~200 is guaranteed
        plan = []
        for s in (160, 200, 240, 300, 360, 420, 480, 540, 600, 660, 700):
            plan.append((1, 40))
            plan.append((32, s))
    else:
        raise SystemExit(f"bad DIAG_MODE {MODE}")

    for i, (rows, seq) in enumerate(plan):
        ms = run(rows, seq)
        rss, hwm = status()
        print(
            f"[grow] run {i+1:2d} {rows:>2}x{seq:<4} {ms:7.0f} ms   "
            f"RSS {rss:7.0f} MB  VmHWM {hwm:7.0f} MB",
            file=sys.stderr,
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
