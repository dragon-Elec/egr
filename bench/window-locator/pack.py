#!/usr/bin/env python3
"""Budget packing: select windows by MaxSim, re-assemble them IN ORIGINAL ORDER.

This is the EviRerank step the earlier BM25-pack arm never actually performed
(its selector matched nothing, so "packed" == window 0 — see REPORT_BM25.md).

THE FOUR STEPS, in the order the paper does them:

1. score every grid window with per-token MaxSim (existing math, unchanged);
2. select by descending score until the UNIQUE TOKEN BUDGET is reached —
   overlaps counted once, tracked as merged token ranges rather than a window
   count, because 32@16 overlaps its neighbour by half;
3. sort the selected windows by ORIGINAL POSITION and merge overlapping or
   adjacent ranges into contiguous spans;
4. rebuild the text from the ORIGINAL CHUNK BYTES via the token→char offsets,
   snapped outward to word boundaries, joined with SEPARATOR.

Step 4 is why this file carries its own span bookkeeping: detokenizing would
hand the judge text the source never contained, and every other arm judges
source-shaped text.
"""
import bisect
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from locator_maxsim import word_spans  # noqa: E402

SEPARATOR = "\n…\n"          # recorded in the prereg; changing it is a new arm
BUDGET_TOKENS = 600


def merge_ranges(ranges, adjacency=0):
    """Merge (lo, hi) token ranges, treating a gap <= `adjacency` as contiguous.

    Adjacent windows (end == next start) always merge: keeping them apart would
    insert the separator mid-sentence, which changes what the judge reads.
    """
    if not ranges:
        return []
    rr = sorted(ranges)
    out = [list(rr[0])]
    for lo, hi in rr[1:]:
        if lo <= out[-1][1] + adjacency:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def packed_len(ranges):
    """Unique tokens covered by merged ranges — the budget currency."""
    return sum(b - a for a, b in merge_ranges(ranges))


def select(win_scores, windows, budget, head_anchored=False):
    """Pick windows by score under a UNIQUE-TOKEN budget.

    `windows` are (text, w0, w1, t_lo, t_hi): word indices w0..w1 and
    half-open TOKEN range t_lo..t_hi.
    Returns (chosen_indices, unique_tokens, merged_ranges).

    Greedy by score is the paper's rule and is also what makes this cheap: we
    never re-score, and the budget is checked against the MERGED length, so a
    window that overlaps what we already have is nearly free and a window that
    extends the text costs only its new tokens.
    """
    order = sorted(range(len(win_scores)), key=lambda i: -win_scores[i])
    chosen = []
    ranges = []
    if head_anchored and windows:
        # The FIRST window in original position, not the best-scoring one: the
        # shipped path's strength is head awareness, and "anchor the head" must
        # mean the head or it means nothing.
        head = min(range(len(windows)), key=lambda i: windows[i][1])
        chosen.append(head)
        ranges.append((windows[head][3], windows[head][4]))
        if packed_len(ranges) >= budget:
            return chosen, packed_len(ranges), merge_ranges(ranges)
    for i in order:
        if i in chosen:
            continue
        lo, hi = windows[i][3], windows[i][4]
        cand = ranges + [(lo, hi)]
        if packed_len(cand) > budget:
            continue          # skip and keep looking for a cheaper window
        chosen.append(i)
        ranges = cand
        if packed_len(ranges) >= budget:
            break
    return chosen, packed_len(ranges), merge_ranges(ranges)


def char_span_for_token_range(offsets, words, t_lo, t_hi):
    """Token range -> (char_lo, char_hi), snapped OUTWARD to whole words."""
    if t_hi <= t_lo or not offsets:
        return None
    c0 = offsets[min(t_lo, len(offsets) - 1)][0]
    c1 = offsets[min(t_hi, len(offsets)) - 1][1]
    starts = [w[0] for w in words]
    w0 = max(bisect.bisect_right(starts, c0) - 1, 0)
    w1 = min(max(bisect.bisect_left(starts, c1), w0 + 1), len(words))
    return words[w0][0], words[w1 - 1][1]


def pack_text(body, offsets, merged_ranges):
    """Concatenate merged spans IN ORIGINAL ORDER from the source bytes."""
    words = word_spans(body)
    if not words:
        return ""
    parts = []
    for lo, hi in merged_ranges:
        cs = char_span_for_token_range(offsets, words, lo, hi)
        if cs is None:
            continue
        parts.append(body[cs[0]:cs[1]])
    return SEPARATOR.join(parts)


def token_windows_with_ranges(body, span, stride, loc):
    """(text, w0, w1, t_lo, t_hi) for each grid window.

    Token ranges are HALF-OPEN over the KEPT (non-UNK) token sequence, which is
    the same sequence `_matrix` scores — so a range here indexes exactly the
    rows that produced its score.
    """
    words = word_spans(body)
    if not words:
        return []
    _, offs = loc.encode_kept(body)
    if not offs:
        return []
    starts = [w[0] for w in words]
    if len(offs) <= span:
        return [(body[words[0][0]:words[-1][1]], 0, len(words), 0, len(offs))]
    out = []
    t0 = 0
    while t0 < len(offs):
        t1 = min(t0 + span, len(offs))
        c0, c1 = offs[t0][0], offs[t1 - 1][1]
        w0 = max(bisect.bisect_right(starts, c0) - 1, 0)
        w1 = min(max(bisect.bisect_left(starts, c1), w0 + 1), len(words))
        out.append((body[words[w0][0]:words[w1 - 1][1]], w0, w1, t0, t1))
        if t1 >= len(offs):
            break
        t0 += stride
    return out
