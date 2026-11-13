#!/usr/bin/env python
"""Shared helpers: build 28-pair candidate sets (whole-chunk + ~110-word slice)
from egr's probe corpus, tokenize, run ORT sessions."""
import os, re, random
import numpy as np

CORPUS = "/media/ray/data/maintainance/basic-RE/egr/probe/corpus"
QUERIES = "/media/ray/data/maintainance/basic-RE/egr/probe/queries.tsv"

SUBDIRS = ["", "data/", "logs/", "ops/", "docs/", "lib/", "tests/"]

def resolve_target(target):
    """queries.tsv targets are basenames; files live in corpus root or a subdir."""
    for sub in SUBDIRS:
        p = os.path.join(CORPUS, sub, target)
        if os.path.exists(p):
            return p
    return None

def read_queries():
    qs = []
    with open(QUERIES) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[2]:
                q = {"kind": parts[0], "type": parts[1], "query": parts[2]}
                q["targets"] = parts[3].split("|") if len(parts) > 3 and parts[3] else []
                qs.append(q)
    return qs

def chunk_file(path, cap=2000):
    """Coarse egr-like chunker: split on blank lines, HARD-cap ~2000 chars
    (minified files have no blank lines, so uncapped paragraphs explode the
    attention matrix)."""
    text = open(path, encoding="utf-8", errors="replace").read()
    paras = re.split(r"\n\s*\n", text)
    chunks, cur = [], ""
    for p in paras:
        # hard-slice any oversized paragraph on line boundaries, then char boundaries
        while len(p) > cap:
            cut = p.rfind("\n", 0, cap)
            cut = cut if cut > cap // 2 else cap
            piece, p = p[:cut], p[cut:].lstrip("\n")
            if len(cur) + len(piece) + 2 > cap and cur:
                chunks.append(cur.strip())
                cur = ""
            cur = (cur + "\n\n" + piece) if cur else piece
        if cur and len(cur) + len(p) + 2 > cap:
            chunks.append(cur.strip())
            cur = p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur.strip():
        chunks.append(cur.strip())
    return [c for c in chunks if c]

def slice_110w(text, cap=660):
    """~150-token window (~660 chars at ~4.4 chars/token for this tokenizer).
    Char-based, NOT word-based: minified/CSV text has no whitespace, so word
    splitting produces one giant 'word' and a multi-thousand-char slice."""
    if len(text) <= cap:
        return text
    start = max(0, len(text) // 2 - cap // 2)
    s = text[start:start + cap]
    # prefer starting at a line boundary if one is close (keeps it realistic)
    nl = s.find("\n", 0, 80)
    return s[nl + 1:] if nl >= 0 else s

def pick_queries(n=8, seed=1):
    """Diverse queries with distinct target files (spread across types)."""
    qs = read_queries()
    seen, chosen = set(), []
    # interleave kinds for diversity
    order = []
    by_rank = {}
    for q in qs:
        order.append(q)
    random.Random(seed).shuffle(order)
    for q in order:
        if not q["targets"]:
            continue
        t = q["targets"][0]
        if t in seen:
            continue
        f = resolve_target(t)
        if not f or os.path.getsize(f) < 200:
            continue
        seen.add(t)
        chosen.append((q, f))
        if len(chosen) >= n:
            break
    return chosen

def best_matching_chunk(fpath, query):
    """Chunk of the correct file with max lexical overlap with the query —
    stand-in for the correct retrieval hit."""
    best, bs = None, -1.0
    qtoks = set(re.findall(r"\w+", query.lower()))
    for c in chunk_file(fpath):
        ctoks = set(re.findall(r"\w+", c.lower()))
        s = len(qtoks & ctoks) / (1 + len(c) / 4000)
        if s > bs:
            best, bs = c, s
    return best

def distract_pool(exclude_paths, seed=42):
    """All chunks from all corpus files except the target files."""
    pool = []
    exclude = set(os.path.abspath(p) for p in exclude_paths)
    for root, _, files in os.walk(CORPUS):
        for name in files:
            p = os.path.abspath(os.path.join(root, name))
            if p in exclude:
                continue
            try:
                for c in chunk_file(p):
                    pool.append((p, c))
            except Exception:
                continue
    random.Random(seed).shuffle(pool)
    return pool

def make_candidate_set(query, correct_path, pool, rng, shape="chunk"):
    """Return list of 28 (label, text) candidates: 1 correct + 27 distractors."""
    if shape == "chunk":
        correct = best_matching_chunk(correct_path, query)
    else:
        correct = slice_110w(open(correct_path, encoding="utf-8", errors="replace").read())
    cands = [("correct", correct)]
    used = {correct_path}
    i = 0
    while len(cands) < 28 and i < len(pool):
        p, c = pool[i]; i += 1
        if p in used:
            continue
        text = c if shape == "chunk" else slice_110w(c)
        if not text:
            continue
        cands.append((p, text))
    rng.shuffle(cands)
    return cands

def encode(model_dir, queries, texts):
    """Tokenize query/text pairs with HF tokenizers (fast), return ORT feed."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    enc = tok.encode_batch(list(zip(queries, texts)))
    maxlen = max(len(e.ids) for e in enc)
    ids = np.zeros((len(enc), maxlen), dtype=np.int64)
    mask = np.zeros((len(enc), maxlen), dtype=np.int64)
    for i, e in enumerate(enc):
        ids[i, :len(e.ids)] = e.ids
        mask[i, :len(e.attention_mask)] = e.attention_mask
    return ids, mask
