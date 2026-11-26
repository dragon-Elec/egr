#!/usr/bin/env python3
"""How many rustc jobs fit in the RAM this box has right now.

The old rule was a flat 1.2 GB per crate, which over-counts light crates and
under-counts the heavy ones, so it picked 2 jobs in conditions that fit 3. This
script answers the same question from a measured peak instead of a guess.

Measured peaks on this box (i5-12400F, 7.6 GB), 2026-11-26:

    egr / egr-core rustc            1,150 MB
    burn / cubecl / wgpu externals  1,200-1,800 MB
    pliron_spirv (SPIR-V stack)     1,852 MB

`--peak` defaults to 1,200 MB, which is the class our own crates and most of
burn/cubecl measure. Pass `--peak 1850` when the build will reach
`pliron_spirv` (a cold SPIR-V build), and `--peak 1150` for a front-end-only
rebuild. Verified 2026-11-26: a two-job release build of `egr-gpu` took 5m16
real / 9m55 user and never dropped below ~2.1 GB available, so 2 was the right
answer at ~3.4 GB — 3 would not have fitted and is not what this script
recommends.

Usage:
    python3 bench/tools/jobs.py                 # what to pass as CARGO_BUILD_JOBS
    python3 bench/tools/jobs.py --peak 1850     # the SPIR-V worst case
    python3 bench/tools/jobs.py --command       # print the whole build command
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

MEMINFO = Path("/proc/meminfo")


def available_mb() -> int:
    """MemAvailable in MB: what a new process can ask for without swapping."""
    for line in MEMINFO.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise SystemExit("MemAvailable missing from /proc/meminfo")


def physical_cores() -> int:
    """Distinct (physical id, core id) pairs, not os.cpu_count()'s threads.

    The difference matters here: 6 physical cores at 12 threads on this box, and
    two rustcs per physical core is what turns a compile into a swap storm.
    """
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return os.cpu_count() or 1
    seen: set[tuple[str, str]] = set()
    phys = core = None
    for line in text.splitlines() + [""]:
        if line.startswith("physical id"):
            phys = line.split(":")[1].strip()
        elif line.startswith("core id"):
            core = line.split(":")[1].strip()
        elif not line.strip() and phys is not None and core is not None:
            seen.add((phys, core))
            phys = core = None
    return len(seen) or (os.cpu_count() or 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--peak", type=int, default=1200, help="MB per rustc (default 1200)")
    ap.add_argument("--reserve", type=int, default=800, help="MB kept for the desktop")
    ap.add_argument("--max", type=int, default=0, help="cap jobs (0 = no cap)")
    ap.add_argument("--command", action="store_true", help="print a full build command")
    args = ap.parse_args()

    avail = available_mb()
    cores = physical_cores()
    budget = avail - args.reserve
    jobs = max(0, budget // args.peak)
    capped = min(cores, jobs) if args.max == 0 else min(cores, jobs, args.max)

    if capped < 1:
        print(
            f"avail {avail} MB, reserve {args.reserve} MB, peak {args.peak} MB -> "
            f"no job fits. Free RAM (leaked MCP servers, idle daemons) or wait.",
            file=sys.stderr,
        )
        return 1

    print(f"cores {cores} physical, avail {avail} MB, reserve {args.reserve} MB, "
          f"peak {args.peak} MB -> CARGO_BUILD_JOBS={capped}")

    if args.command:
        repo = Path(__file__).resolve().parents[2]
        sentinel = repo / "bench/tools/sentinel.py"
        print()
        print(f"cd {repo}")
        print(
            f"env -u ORT_DYLIB_PATH CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS={capped} \\\n"
            f"  python3 {sentinel} --ceiling-ram {args.reserve} -- \\\n"
            f"  timeout 2400 cargo build --release --workspace"
        )
        if not shutil.which("cargo"):
            print("\n(warning: cargo is not on PATH)", file=sys.stderr)
        if (repo / "target").exists():
            print("\n(warning: a local target/ exists; the shared one is "
                  f"{(repo / '.cargo/config.toml').read_text(encoding='utf-8').split('target-dir = ')[1].splitlines()[0].strip(chr(34))} "
                  "— do not mix them)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
