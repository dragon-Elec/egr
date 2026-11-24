#!/usr/bin/env python3
"""Time one Score round-trip of the banked 28-pair batch through the daemon.

The report table asks for "judge ms (28 pairs)". `quick` reranks whatever its
union holds, so this drives the protocol directly with the fixed fixture
`results/hs1_batch28.txt` (line 0 = query, lines 1..28 = candidates), which is
the shape the shipped rerank actually uses.

Warm numbers only: the first request pays burn-wgpu's per-shape autotune, so
that is measured separately and labelled as the cold cost.
"""
import json, socket, struct, sys, time

SOCK = "/run/user/1000/egr/daemon.sock"
FIX = "/media/ray/data/maintainance/basic-RE/egr/bench/hs-rerank-1/results/hs1_batch28.txt"

def call(req: dict, timeout=180):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(SOCK)
    body = json.dumps(req, ensure_ascii=False).encode()
    s.sendall(struct.pack(">I", len(body)) + body)
    hdr = b""
    while len(hdr) < 4:
        hdr += s.recv(4 - len(hdr))
    n = struct.unpack(">I", hdr)[0]
    data = b""
    while len(data) < n:
        chunk = s.recv(n - len(data))
        if not chunk:
            break
        data += chunk
    s.close()
    return json.loads(data)

def main():
    runtime = sys.argv[1] if len(sys.argv) > 1 else "ort"
    lines = [l for l in open(FIX, encoding="utf-8").read().splitlines() if l.strip()]
    query, docs = lines[0], lines[1:]
    print(f"runtime={runtime} query={query!r} docs={len(docs)}")

    model_id = None
    # Resolve the judge model_id from status so Score names the right resident.
    st = call({"op": "stats"})
    for r in st.get("residents", []):
        if r.get("kind") == "scorer" and r.get("runtime") == runtime:
            model_id = r["model_id"]
    if model_id is None:
        print(f"NO {runtime} SCORER RESIDENT — run a {runtime} query first"); sys.exit(2)

    req = {"op": "score", "query": query, "documents": docs,
           "model_id": model_id, "runtime": runtime}

    t0 = time.time()
    r0 = call(req)
    cold = (time.time() - t0) * 1000
    if "scores" not in r0:
        print("FATAL:", r0); sys.exit(1)
    print(f"cold(first): {cold:.1f} ms   scores={len(r0['scores'])}")
    print(f"  first score {r0['scores'][0]:+.4f}  last {r0['scores'][-1]:+.4f}")

    warm = []
    for _ in range(5):
        t = time.time()
        r = call(req)
        warm.append((time.time() - t) * 1000)
        assert "scores" in r, r
    print(f"warm 28-pair Score: min {min(warm):.1f}  med {sorted(warm)[2]:.1f}  max {max(warm):.1f} ms")
    json.dump({"runtime": runtime, "cold_ms": cold, "warm_ms": warm,
               "scores": r["scores"]},
              open(f"/tmp/opencode/batch28_{runtime}.json", "w"))

if __name__ == "__main__":
    main()
