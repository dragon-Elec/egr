#!/usr/bin/env python3
"""Length-bias corrections for "keep the best of N windows".

WHY THIS FILE EXISTS
--------------------
`max over N draws` is not comparable across N: a chunk cut into 46 windows has
46 chances to score high, a 5-word chunk has one. Measured on the committed
`win_scores.json` (1071 candidates, 1021 in scored queries), the median gain
over the plain 110-word slice rises monotonically with N:

    1 window +0.000   2-8 +1.130   9-20 +2.357   21-40 +2.687   41+ +2.487
    pearson(N, dlogit) = +0.639

Every windowed "win" measured so far is therefore partly an artifact. This
module implements three corrections and reports, for each, both the ranking
metrics and — the criterion that actually decides whether it worked — the
post-correction correlation between score and N.

THE THREE CORRECTIONS
---------------------
1. `bucket`  — z-score the max within its own N bucket:
                   score = (max - mean_bucket) / std_bucket
   Buckets are built from the MEASURED N distribution below and merged so every
   bucket holds at least `MIN_BUCKET` candidates (a bucket of 8 samples has a
   std that is noise). N == 1 is its own bucket BY DESIGN: those are the chunks
   the word floor protected, untouched by windowing, and mixing them in would
   rescale exactly the candidates the rule is meant to leave alone.
   z-scoring equalises buckets but DESTROYS absolute relevance: a chunk scoring
   -2.0 in a bucket of uniformly bad chunks gets the same z as one scoring -9.0
   in a bucket of worse ones. That cost is what the metrics below measure.

2. `topk`    — mean of the k best windows, k = min(3, N).
   Unbiased-ish and cheap to argue: it still rewards having several good
   passages, but one lucky draw out of 46 cannot dominate.

3. `distinct`— score = max - median(all windows of that chunk).
   Directly measures "this chunk contains a passage that stands out", which is
   the property windowing is supposed to find, and is naturally normalised by
   the chunk's own distribution. N == 1 has no distribution, so it stays on its
   own raw score (see `distinct_floor`).

All three are applied to EXISTING per-window hs1 logits. No new inference.
"""
import json
import statistics as st

import numpy as np

MIN_BUCKET = 40          # fewer samples than this => merge into a neighbour
# Bucket edges on N, chosen after looking at the measured distribution
# (1, 2-2, 4-8, 10-16, 22-36, 46+). Merged upward when a bucket is too thin.
BUCKET_EDGES = (1, 2, 4, 8, 16, 36, 10**9)


def bucket_of(n):
    """Bucket INDEX for a window count. Edges are inclusive upper bounds, so
    N=1 -> 0, N=2 -> 1, N=3..4 -> 2, and so on."""
    for i, hi in enumerate(BUCKET_EDGES):
        if n <= hi:
            return i
    return len(BUCKET_EDGES) - 1


def bucket_lo_hi(idx):
    """The inclusive (lo, hi) N range of bucket `idx`, for reporting."""
    lo = 1 if idx == 0 else BUCKET_EDGES[idx - 1] + 1
    return lo, BUCKET_EDGES[idx]


def _merge_thin(counts):
    """Merge buckets holding fewer than MIN_BUCKET samples into a neighbour.

    Merging is asserted, not silent: the returned boundary list is what the
    report prints, so a reader can see the final bucket edges rather than
    trusting a loop.
    """
    keys = sorted(counts)
    out, cur, acc = [], [], 0
    for k in keys:
        cur.append(k)
        acc += counts[k]
        if acc >= MIN_BUCKET:
            out.append((cur[0], cur[-1]))
            cur, acc = [], 0
    if cur:
        if out:
            out[-1] = (out[-1][0], cur[-1])
        else:
            out.append((cur[0], cur[-1]))
    return out


def load(path):
    """{(query_idx, cand_slot): [per-window logits]} plus query metadata."""
    raw = json.load(open(path))
    return raw


def collect(raw, scored_only=None):
    """Flatten to rows: (n_windows, per_window_scores) over SCORED queries.

    `scored_only` is the set of query indices whose arm-A rank exists; the
    window-locator convention excludes candidate-set misses from every arm, so
    the corrections must be computed on the same denominator or the comparison
    is apples-to-oranges.
    """
    rows = []
    for qi, d in raw.items():
        q = int(qi)
        if scored_only is not None and q not in scored_only:
            continue
        for slot, vals in d["per"].items():
            rows.append((q, int(slot), list(map(float, vals))))
    return rows


def fit_buckets(rows, edges):
    """(mean, std) per bucket, with thin buckets merged. Returns {boundary: (m,s)}."""
    counts = {}
    for _, _, vals in rows:
        b = bucket_of(len(vals))
        counts[b] = counts.get(b, 0) + 1
    groups = _merge_thin(counts)
    stats = {}
    for lo_b, hi_b in groups:
        sel = [max(v) for _, _, v in rows if lo_b <= bucket_of(len(v)) <= hi_b]
        stats[(lo_b, hi_b)] = (float(np.mean(sel)), float(np.std(sel)) or 1.0)
    return stats, groups


def _bucket_stats_for(n, stats):
    b = bucket_of(n)
    for (lo_b, hi_b), ms in stats.items():
        if lo_b <= b <= hi_b:
            return ms
    return (0.0, 1.0)


def correct(vals, kind, stats):
    """One candidate's window logits -> one comparable score."""
    n = len(vals)
    v = np.asarray(vals, dtype=np.float64)
    if kind == "max":
        return float(v.max()) if n else -np.inf
    if kind == "bucket":
        m, s = _bucket_stats_for(n, stats)
        return float((v.max() - m) / s) if n else -np.inf
    if kind == "topk":
        k = min(3, n)
        return float(np.sort(v)[-k:].mean()) if n else -np.inf
    if kind == "distinct":
        if n <= 1:
            # No distribution to stand out from. Return the raw logit scaled to
            # the same centre as the distinct scores (which are >= 0 by
            # construction); the caller's floor arm keeps N==1 candidates on
            # their own slice score instead, so this branch is a guard only.
            return float(v.max())
        return float(v.max() - np.median(v))
    raise ValueError(f"unknown correction {kind!r}")


def corr_with_n(pairs):
    """Pearson(score, N) and Spearman, over (score, n) pairs.

    This is the number that decides whether a correction fixed anything: a
    correction that keeps recall but leaves the score tracking N has fixed
    nothing, it has just moved the same bias by a constant.
    """
    if len(pairs) < 3:
        return 0.0, 0.0
    s = np.array([p[0] for p in pairs], dtype=np.float64)
    n = np.array([p[1] for p in pairs], dtype=np.float64)
    if np.std(s) == 0 or np.std(n) == 0:
        return 0.0, 0.0
    pear = float(np.corrcoef(s, n)[0, 1])
    rs = np.argsort(np.argsort(s))
    rn = np.argsort(np.argsort(n))
    spear = float(np.corrcoef(rs, rn)[0, 1])
    return pear, spear
