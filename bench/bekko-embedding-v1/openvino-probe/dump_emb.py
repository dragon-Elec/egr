#!/usr/bin/env python
"""Dump embeddings for ONE runtime into .npy files; compare in a later process.

Why two processes: AGENTS.md OOM rule -- this box has ~2 GB available and two
runtimes (ORT 199 MB session + OV 199 MB IR) plus activation arenas would
co-load. The comparison is pure numpy and needs no runtime at all, so it runs
after both dumps exist.

Everything dumped here is the EXACT input the other runtime sees:
  texts   : texts.json's 20 strings, embedded ONE AT A TIME so both runtimes
            see identical shapes (batch composition must not be a confounder
            in a numerics diff).
  sanity  : the 3 commit-referenced pairs (REPORT.md: AWS 0.68/0.70 vs cooking 0.15/0.17)
  probe   : the 110-word chunk slices + queries used by run_bigate.py's probe
            stratum, so ranks are diffable against ranks_bekko_probe.json.

Usage:
  dump_emb.py --runtime ov  --out vectors/ov     # process 1 (OV only)
  dump_emb.py --runtime ort --out vectors/ort    # process 2 (ORT only)
  compare.py --ov vectors/ov --ort vectors/ort
  verify.py                                      # independent hand-checks

``vectors/`` is committed (396 KB) so the comparison is re-derivable without
the 199 MB weights: /tmp is wiped on reboot and these are the only copies of
the per-runtime embeddings.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = "/media/ray/data/maintainance/basic-RE/egr"
GATE = f"{EGR}/bench/ettin-reranker/results/eval-gate"
SLICE_WORDS = 110  # run_bigate.py's probe slice -- must match or ranks differ


def load_probe():
    pools = json.load(open(f"{GATE}/probe_pools.json"))
    chunks = json.load(open(f"{GATE}/probe_chunks.json"))
    docs = [" ".join(c["body"].split()[:SLICE_WORDS]) for c in chunks]
    return pools, docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", required=True, choices=["ov", "ort"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip", default="", help="comma list: texts,probe")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.split(",")))

    sys.path.insert(0, HERE)
    from emb_lib import get, peak_mb, rss_mb

    payload = json.load(open(f"{HERE}/texts.json"))
    pools, probe_docs = load_probe()

    t0 = time.time()
    m = get(a.runtime)
    print(f"[{a.runtime}] load {time.time() - t0:.2f}s  rss {rss_mb():.0f} MB", flush=True)

    # ---- sanity: query + 3 docs, the commit-referenced case ----------------
    san = payload["sanity"]
    qv = m.embed([san["query"]])[0]
    dvs = m.embed(san["docs"])
    np.save(f"{a.out}_sanity_q.npy", qv)
    np.save(f"{a.out}_sanity_d.npy", dvs)
    sims = dvs @ qv
    print(f"[{a.runtime}] sanity sims {[f'{s:.4f}' for s in sims]}", flush=True)

    # ---- 20 texts, one at a time (identical shapes across runtimes) -------
    if "texts" not in skip:
        vecs = []
        for i, rec in enumerate(payload["texts"]):
            vecs.append(m.embed([rec["text"]])[0])
            if i % 5 == 4:
                print(f"  [{a.runtime}] {i + 1}/20 texts  rss {rss_mb():.0f} MB", flush=True)
        np.save(f"{a.out}_texts.npy", np.array(vecs, dtype=np.float32))

    # ---- probe stratum: docs once, then each query ------------------------
    if "probe" not in skip:
        dv = m.embed([m.ceremony_doc("", d) for d in probe_docs])
        np.save(f"{a.out}_probe_docs.npy", dv)
        qvs = []
        for i, p in enumerate(pools):
            qvs.append(m.embed([m.ceremony_query(p["query"])])[0])
            if i % 10 == 9:
                print(f"  [{a.runtime}] {i + 1}/{len(pools)} queries  rss {rss_mb():.0f} MB",
                      flush=True)
        np.save(f"{a.out}_probe_queries.npy", np.array(qvs, dtype=np.float32))

    print(f"[{a.runtime}] DONE  peak rss {peak_mb():.0f} MB  wall {time.time() - t0:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
