#!/usr/bin/env python3
"""Time the numpy int8 scan against a pure-Python loop, same file, same query.

Not a test: a one-off measurement so the scan's shape is a number, not a
guess. The pure-Python arm dequantizes and scores one row at a time with
`struct`-free int arithmetic — the honest baseline a hand-rolled port would
have shipped.

Usage:
    python3 tools/bench_scan.py [--rows 20000] [--dim 256] [--repeats 3]
"""

import argparse
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pyegr.vectors import HEADER_FIXED, VectorIndex  # noqa: E402


def build_synthetic(path: Path, rows: int, dim: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.integers(-127, 128, size=(rows, dim), dtype=np.int16).astype(np.int8)
    scales = rng.uniform(0.05, 1.0, size=dim).astype(np.float32)
    out = bytearray()
    out += b"EGR2"
    out += dim.to_bytes(4, "little")
    out += rows.to_bytes(4, "little")
    out += b"\x00" * (HEADER_FIXED - 12)
    out += scales.tobytes()
    out += np.arange(1, rows + 1, dtype=np.int64).tobytes()
    out += raw.astype(np.uint8).tobytes()
    path.write_bytes(bytes(out))
    return scales


def pure_python_scan(
    path: Path, dim: int, rows: int, q: list[float], top_k: int
) -> list[tuple[int, float]]:
    data = path.read_bytes()
    scales_off = HEADER_FIXED
    scales = list(struct.unpack(f"<{dim}f", data[scales_off:scales_off + dim * 4]))
    rowids_off = scales_off + dim * 4
    rowids = struct.unpack(f"<{rows}q", data[rowids_off:rowids_off + rows * 8])
    data_off = rowids_off + rows * 8
    scored: list[tuple[int, float, float]] = []
    for row in range(rows):
        base = data_off + row * dim
        dot = 0.0
        vn = 0.0
        for i in range(dim):
            byte = data[base + i]
            if byte >= 128:
                byte -= 256
            v = byte / 127.0 * scales[i]
            dot += q[i] * v
            vn += v * v
        if vn > 0.0:
            scored.append((row, dot / vn**0.5, vn))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [(rowids[row], score) for row, score, _ in scored[:top_k]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=20_000)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="egr-bench-scan-") as td:
        path = Path(td) / "vectors.bin"
        build_synthetic(path, args.rows, args.dim)
        rng = np.random.default_rng(11)
        q32 = rng.standard_normal(args.dim).astype(np.float32)
        q32 /= np.float32(np.sqrt(np.sum(q32 * q32)))
        q_list = [float(x) for x in q32]

        with VectorIndex(path) as vi:
            times = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                hits = vi.scan(q32, 10)
                times.append(time.perf_counter() - t0)
        numpy_ms = min(times) * 1000.0

        t0 = time.perf_counter()
        ref = pure_python_scan(path, args.dim, args.rows, q_list, 10)
        pure_ms = (time.perf_counter() - t0) * 1000.0

        assert [h[0] for h in hits] == [h[0] for h in ref], "rankings disagree"
        max_delta = max(abs(a[1] - b[1]) for a, b in zip(hits, ref))

    print(f"rows={args.rows} dim={args.dim} top_k=10")
    print(f"  numpy int8 (blocked f32 dequant): {numpy_ms:8.2f} ms")
    print(f"  pure Python loop:                 {pure_ms:8.2f} ms")
    print(f"  speedup: {pure_ms / numpy_ms:6.1f}x")
    print(f"  max |score delta| (f32 vs f64 sum): {max_delta:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
