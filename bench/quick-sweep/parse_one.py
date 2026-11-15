#!/usr/bin/env python3
"""parse_one.py — read one `egr quick --json` document from stdin, record the
rank of the expected file into a jsonl accumulator.
Usage: egr quick ... --json | parse_one.py QUERY EXPECTED OUT.jsonl
"""
import json, sys

query, expected, out = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    d = json.load(sys.stdin)
except Exception as e:
    print(f"parse fail: {e}", file=sys.stderr)
    sys.exit(1)

rank = None
for r in d.get("results", []):
    if expected in r.get("path", ""):
        rank = r["rank"]
        break
t = d.get("timings_ms", {})
rec = {
    "query": query,
    "expected": expected,
    "rank": rank,
    "total_ms": t.get("total", 0),
    "rerank_ms": t.get("rerank", 0),
    "mode": d.get("mode"),
    "est_s": d.get("est_seconds"),
}
with open(out, "a") as f:
    f.write(json.dumps(rec) + "\n")
