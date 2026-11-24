#!/usr/bin/env python3
"""Sentinel: guard the box by killing OUR child, never letting the OOM killer pick.

Why this exists
---------------
This box has been OOMed four times. Every time, the kernel did not kill the
process that caused it -- it killed whatever looked cheapest, which meant
opencode serve and both agent sessions died mid-sentence. A watchdog that
watches and then watches the box die is not a watchdog.

So this script inverts the choice: it watches system RAM *and* GPU VRAM, and
when a ceiling is crossed it kills the single heavy child it was pointed at
(one rustc, one egr run), because that child is replaceable and the session is
not. Losing a build costs minutes; losing opencode costs the whole lane.

It is deliberately a separate process from the thing it guards, so that if the
child is the one that gets wedged, the guard still runs.

Usage
-----
    sentinel.py [--ceiling-ram 2560] [--ceiling-vram 6500] -- <command> [args...]

`--ceiling-ram` is a RESERVE, not a budget for the child: it is how much system
RAM is kept AVAILABLE for everything else. The child may use everything above
it. Default 2.5 GiB (2560 MB) — the desktop's own floor is ~2.2 GiB, so this is
the smallest number that does not let a build squeeze the box into the OOM
killer's lap. Before 2026-11-24 the default was 700 MB, which read as "leave
almost nothing" and, combined with callers passing 1200, killed healthy builds
that were legitimately using 2.5 GB. Ray's rule: a build is ALLOWED 2-2.5 GB.

Exits with the child's exit code when the child finishes on its own. Exits 137
when it had to kill the child (same code the kernel would have used, so callers
already treat it as "killed, do not retry").

Environment overrides (so a lane does not have to retype flags):
    EGR_SENTINEL_RAM_MB    default 2560  -- system RAM available RESERVE (child may use the rest)
    EGR_SENTINEL_VRAM_MB   default 6500  -- GPU VRAM used ceiling
    EGR_SENTINEL_GRACE_S   default 20    -- a breach must persist this long
    EGR_SENTINEL_LOG       default /dev/stderr

The grace period matters: autotune spikes allocate and free quickly, and a
sentinel that kills on a single sample would kill every fused run. A real
runaway allocation stays above the ceiling.
"""

import argparse
import os
import signal
import subprocess
import sys
import time

# Resolved at startup rather than hardcoded: this used to be card1, which was
# right on this box and silently disabled GPU monitoring anywhere else (a card
# renumber, a second GPU, a different machine). A sentinel that cannot read VRAM
# now says so out loud instead of guarding only half the box.
VRAM_GLOB = "/sys/class/drm/card*/device/mem_info_vram_used"


def resolve_vram_path():
    import glob
    best = None
    best_used = -1
    for path in sorted(glob.glob(VRAM_GLOB)):
        try:
            with open(path) as f:
                used = int(f.read().strip())
        except (OSError, ValueError):
            continue
        # Prefer the device with the most VRAM in use; ties go to the lowest
        # card number so the choice is deterministic.
        if used > best_used:
            best, best_used = path, used
    return best
MEMINFO = "/proc/meminfo"


def read_available_mb():
    try:
        with open(MEMINFO) as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def read_vram_mb():
    if VRAM_PATH is None:
        return None
    try:
        with open(VRAM_PATH) as f:
            return int(f.read().strip()) // (1024 * 1024)
    except (OSError, ValueError):
        return None


def log(msg, stream):
    stream.write(f"[sentinel {time.strftime('%H:%M:%S')}] {msg}\n")
    stream.flush()


VRAM_PATH = resolve_vram_path()


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--ceiling-ram", type=int,
                    default=int(os.environ.get("EGR_SENTINEL_RAM_MB", "2560")))
    ap.add_argument("--ceiling-vram", type=int,
                    default=int(os.environ.get("EGR_SENTINEL_VRAM_MB", "6500")))
    ap.add_argument("--grace", type=float,
                    default=float(os.environ.get("EGR_SENTINEL_GRACE_S", "20")))
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("usage: sentinel.py [--ceiling-ram MB] [--ceiling-vram MB] -- <cmd>...",
              file=sys.stderr)
        return 2

    logpath = os.environ.get("EGR_SENTINEL_LOG")
    stream = open(logpath, "a") if logpath else sys.stderr

    ram0, vram0 = read_available_mb(), read_vram_mb()
    log(f"guarding pid-group of: {' '.join(cmd[:3])}{' ...' if len(cmd) > 3 else ''}", stream)
    headroom = None if ram0 is None else max(0, ram0 - args.ceiling_ram)
    log(f"start ram_avail {ram0} MB, reserve {args.ceiling_ram} MB -> child may use "
        f"{headroom} MB; vram_used {vram0} MB (ceiling {args.ceiling_vram}), "
        f"grace {args.grace:.0f}s", stream)
    if ram0 is not None and ram0 <= args.ceiling_ram:
        log(f"WARNING: available {ram0} MB is already at or below the {args.ceiling_ram} MB "
            f"reserve — the child will trip the guard as soon as it allocates anything", stream)
    if VRAM_PATH is None:
        log("WARNING: no readable Vulkan VRAM counter; guarding system RAM only", stream)

    # start_new_session puts the child in its own process group so one killpg
    # takes the whole tree (cargo -> rustc, or a shell -> probe). Without this,
    # killing the parent leaves the real memory consumer orphaned and running,
    # which is exactly the failure that OOMed this box on 2026-11-17.
    proc = subprocess.Popen(cmd, start_new_session=True)
    pgid = proc.pid

    breach_since = None
    breach_kind = None
    peak_ram_low = None
    peak_vram = vram0 or 0

    try:
        while True:
            code = proc.poll()
            if code is not None:
                log(f"child exited {code} on its own; no intervention", stream)
                return code

            ram = read_available_mb()
            vram = read_vram_mb()
            if ram is not None:
                peak_ram_low = ram if peak_ram_low is None else min(peak_ram_low, ram)
            if vram is not None:
                peak_vram = max(peak_vram, vram)

            kind = None
            if ram is not None and ram < args.ceiling_ram:
                kind = f"system RAM available {ram} MB < floor {args.ceiling_ram} MB"
            elif vram is not None and vram > args.ceiling_vram:
                kind = f"GPU VRAM used {vram} MB > ceiling {args.ceiling_vram} MB"

            if kind is None:
                if breach_since is not None:
                    log(f"breach cleared after {time.time() - breach_since:.0f}s; not killing",
                        stream)
                breach_since = None
                breach_kind = None
            else:
                if breach_since is None:
                    breach_since = time.time()
                    breach_kind = kind
                    log(f"BREACH ({kind}); watching {args.grace:.0f}s before killing", stream)
                elif time.time() - breach_since >= args.grace:
                    # Kill the CHILD's group, never anything else. This is the
                    # whole point: the session survives, the build does not.
                    log(f"BREACH HELD {time.time() - breach_since:.0f}s ({breach_kind}) "
                        f"-> SIGTERM pgid {pgid}", stream)
                    try:
                        os.killpg(pgid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    time.sleep(3)
                    if proc.poll() is None:
                        log(f"still alive after SIGTERM -> SIGKILL pgid {pgid}", stream)
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    proc.wait()
                    log(f"KILLED by sentinel. peak ram_low {peak_ram_low} MB, "
                        f"peak vram {peak_vram} MB. Child is replaceable, session is not.",
                        stream)
                    return 137

            time.sleep(args.interval)

    except KeyboardInterrupt:
        log("interrupted; forwarding SIGTERM to child group", stream)
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        proc.wait()
        return 130


if __name__ == "__main__":
    sys.exit(main())
