"""Control: does the in-process potion gather reproduce the daemon's?

The E2.5 arms replace the daemon's `Embed` with `LocalStaticEmbedder`, so a
difference between the two gathers would be attributed to weighting. `--no-daemon
--fast` runs the static leg ONLY through the local table (no judge, no socket);
the same query through the daemon with `--fast` is the same leg on ort. Compare
the printed static cosines.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = "/media/ray/data/scratch/egr-stage1"
TREE = "/tmp/opencode/stage1/coreb-tree"


def run(query: str, extra: list[str], env_extra: dict[str, str]) -> dict[str, float]:
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    env["EGR_SOCKET"] = "/tmp/opencode/stage1/d.sock"
    env.update(env_extra)
    argv = [f"{ROOT}/egr", "quick", query, TREE, "--json", "--k", "10",
            "--detail", "snippet", "--fast", "--per-file", "3", *extra]
    p = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=300)
    if p.returncode != 0:
        raise SystemExit(f"rc={p.returncode}: {p.stderr or p.stdout}")
    doc = json.loads(p.stdout)
    return {f"{r['path']}:{r['line']}": r["cosine"] for r in doc["results"]}


def main() -> int:
    queries = json.load(open(f"{ROOT}/bench/stage1/results/e22-off-coreb.json"))["queries"]
    worst = 0.0
    for q in queries[:3]:
        daemon = run(q["query"], [], {})
        local = run(q["query"], ["--no-daemon"], {})
        keys = sorted(set(daemon) & set(local))
        print(f"i={q['i']} common_hits={len(keys)} "
              f"daemon_only={len(set(daemon) - set(local))} "
              f"local_only={len(set(local) - set(daemon))}")
        for k in keys:
            worst = max(worst, abs(daemon[k] - local[k]))
        print("  order daemon:", [k.split("coreb-tree/")[-1] for k in daemon])
        print("  order local :", [k.split("coreb-tree/")[-1] for k in local])
    print(f"max |cosine delta| over common hits: {worst:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
