#!/usr/bin/env python3
"""Where does the window-max gain come from? A length-bias check.

POST-HOC. The pre-registered arms (see REPORT_WIDTH.md) were scored first; this
script exists because B32's found@10 gain looked too clean to accept.

It re-reads the stored per-window hs1 scores (`win_scores.json`) and asks two
questions:

  1. Is the score a chunk gets under "keep the best window" a function of how
     MANY windows it got? (It is: median dlogit rises +0 -> +2.7 with window
     count, pearson +0.64.)
  2. Does B32's recall advantage survive penalising that? (Partly: found@10
     stays 47 up to pen=0.5, but ordering collapses. With 2 recovered queries
     out of 48, that is not evidence of better relevance.)

Run:  python3 bias_check.py win_scores.json ../window-locator-hs1/arms.json
"""
import json
import sys

import numpy as np


def main():
    scores = json.load(open(sys.argv[1]))
    ref = {r["idx"]: r for r in json.load(open(sys.argv[2]))["records"]}

    # (n_windows, delta vs the candidate's S110 logit) for every candidate whose
    # S110 score is on record in arms.json.
    rows = []
    for qi, d in scores.items():
        qi = int(qi)
        r = ref.get(qi)
        if not r or r.get("rank_A") is None:
            continue
        for k, v in d["per"].items():
            rows.append((len(v), None, d["names"][int(k)], v))

    print(f"candidates with window data: {sum(len(d['per']) for d in scores.values())}")

    def metrics(pen):
        t1 = t3 = rec = 0
        n = 0
        mrr = 0.0
        for qi, d in scores.items():
            qi = int(qi)
            if ref.get(qi, {}).get("rank_A") is None:
                continue
            order = sorted(
                ((max(v) - pen * np.log1p(len(v)), int(k)) for k, v in d["per"].items()),
                reverse=True,
            )
            rank = next(
                (p for p, (_, k) in enumerate(order, 1) if d["names"][k] in d["targets"]),
                None,
            )
            n += 1
            t1 += rank == 1
            t3 += bool(rank and rank <= 3)
            rec += bool(rank and rank <= 10)
            mrr += (1.0 / rank) if rank else 0.0
        return t1, t3, rec, round(mrr / n, 4), n

    print(f"{'penalty':>8} {'top1':>6} {'top3':>6} {'found':>6} {'MRR':>7}")
    for pen in (0.0, 0.25, 0.5, 0.75, 1.0):
        a = metrics(pen)
        print(f"{pen:8.2f} {a[0]:>3}/{a[4]} {a[1]:>3}/{a[4]} {a[2]:>3}/{a[4]} {a[3]:7.4f}")
    print("\nA reference (arms.json): top1=36 top3=40 found=45 MRR=.8133")

    # which queries carry the whole gain
    print("\nqueries B32 recovers from outside the top 10:")
    for qi, d in sorted(scores.items(), key=lambda kv: int(kv[0])):
        qi = int(qi)
        a = ref.get(qi, {}).get("rank_A")
        order = sorted(((max(v), int(k)) for k, v in d["per"].items()), reverse=True)
        rank = next(
            (p for p, (_, k) in enumerate(order, 1) if d["names"][k] in d["targets"]),
            None,
        )
        if (a is None or a > 10) and rank and rank <= 10:
            nw = [len(v) for v in d["per"].values()]
            print(f"  idx {qi}: A={a} B32={rank} max_windows={max(nw)} total={sum(nw)}")


if __name__ == "__main__":
    main()
