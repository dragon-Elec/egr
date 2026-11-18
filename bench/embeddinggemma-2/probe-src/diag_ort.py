#!/usr/bin/env python3
"""Root-cause the 4 GB RSS blow-up on egr's q8 gemma ONNX.

Two processes were OOM-killed at 19:28:53 and 19:38:59 on this box. The
predecessor's ort_bench.log (19:38) already proves the model was NOT the fp32
one: `model=model_quantized.onnx load 178 ms RSS 56 MB` then the FIRST 32x160
run jumped to `RSS 2133 MB`. So ~2.1 GB arrives on the first real shape and is
independent of a 313 MB weight file.

This script stages the measurement instead of guessing: RSS after load, after a
tiny 1x8, after 1x160, after 32x160 — with the CPU memory arena on and off, and
with intra_op threads 6 (egr's cap) and 1. Whichever knob moves the 2.1 GB is
the cause.

SAFETY: an RSS watchdog thread hard-exits the process above DIAG_LIMIT_MB
(default 2400) so a regression here fails this probe instead of OOM-killing the
box a third time. That is why this runs under a plain `timeout` with a monitor
rather than trusting the script to behave.
"""
import os
import sys
import threading
import time

import numpy as np
import onnxruntime as ort

LIMIT_MB = float(os.environ.get("DIAG_LIMIT_MB", "2400"))
ARENA = os.environ.get("DIAG_ARENA", "on") == "on"
THREADS = int(os.environ.get("DIAG_THREADS", "6"))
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
                f"[diag] WATCHDOG: RSS {rss:.0f} MB > {LIMIT_MB:.0f} MB limit; "
                f"exiting instead of OOM-killing the box",
                file=sys.stderr,
                flush=True,
            )
            os._exit(97)
        time.sleep(0.05)


def report(tag):
    rss, hwm = status()
    print(f"[diag] {tag:<28} RSS {rss:8.0f} MB   VmHWM {hwm:8.0f} MB", file=sys.stderr, flush=True)
    return rss


def feed(rows, seq, names):
    ids = np.full((rows, seq), 100, dtype=np.int64)
    f = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
    for name, shape in (
        ("image_features", [0, 512]),
        ("video_features", [0, 512]),
        ("audio_features", [0, 512]),
    ):
        if name in names:
            f[name] = np.zeros(shape, dtype=np.float32)
    return f


def main():
    threading.Thread(target=watchdog, daemon=True).start()

    print(
        f"[diag] model={MODEL.split('/')[-1]} arena={'on' if ARENA else 'OFF'} "
        f"threads={THREADS} limit={LIMIT_MB:.0f} MB",
        file=sys.stderr,
        flush=True,
    )
    report("process start")

    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.enable_cpu_mem_arena = ARENA
    t0 = time.time()
    sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
    print(f"[diag] session load {1000*(time.time()-t0):.0f} ms", file=sys.stderr, flush=True)
    report("after session load")

    names = {i.name for i in sess.get_inputs()}
    print(f"[diag] inputs={sorted(names)}", file=sys.stderr, flush=True)

    for rows, seq in ((1, 8), (1, 160), (32, 160)):
        f = feed(rows, seq, names)
        t = time.time()
        sess.run(None, f)
        print(
            f"[diag] ran {rows}x{seq} in {1000*(time.time()-t):.1f} ms",
            file=sys.stderr,
            flush=True,
        )
        report(f"after {rows}x{seq}")

    print("[diag] done", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
