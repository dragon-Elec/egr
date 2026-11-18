#!/usr/bin/env python3
"""Replica of `egr quick`'s candidate pipeline (potion static leg ∪ FTS5 BM25 leg).

Source of truth, read-only:
  src/quick/route.rs      identifierish(), DEPTH_IDENT=15, DEPTH_NL=25,
                          QUOTA_IDENT=10, QUOTA_NL=0, UNION_CAP=28
  src/quick/mod.rs:507-570 static leg, then transient FTS, then union with
                          per-leg quotas (static first, then BM25, cap 28)
  src/quick/fts.rs        transient FTS5 `tokenize='porter unicode61'`
  src/store/fts.rs        fts_query(): every token as `"tok"*`, joined by AND
  src/quick/render.rs     --per-file default 1 drops later rows of a repeated
                          path (no backfill)

This is a REPLICA, not the shipped path: the daemon/binary path cannot score
alternative rerank windows yet, which is exactly what the probe measures.
"""
import os
import sqlite3

UNION_CAP = 28
DEPTH_IDENT, DEPTH_NL = 15, 25
QUOTA_IDENT, QUOTA_NL = 10, 0


def identifierish(q):
    """src/quick/route.rs identifierish(), transcribed."""
    t = q.strip()
    if not t:
        return False
    has_sep = any(s in t for s in ("/", "::", "_", "."))
    chars = [c for c in t if c.isalnum()]
    if not chars:
        return has_sep
    has_upper = any(c.isupper() for c in chars)
    has_lower = any(c.islower() for c in chars)
    mixed_case = has_upper and has_lower
    screaming = all(not c.islower() for c in chars)
    camel = any(
        c.isupper() and i > 0 and (t[i - 1].islower() or t[i - 1].isnumeric())
        for i, c in enumerate(t)
    )
    digit_in_word = any(c.isnumeric() for c in t) and len(t.split()) <= 2
    return has_sep or camel or mixed_case or (screaming and len(t) <= 40) or digit_in_word


def plan(query):
    ident = identifierish(query)
    return {
        "ident": ident,
        "static_depth": DEPTH_IDENT if ident else DEPTH_NL,
        "bm25_quota": QUOTA_IDENT if ident else QUOTA_NL,
        "union_cap": UNION_CAP,
    }


def fts_tokens(raw):
    """src/store/fts.rs fts_tokens(): alphanumeric + '_', case preserved."""
    out, cur = [], []
    for c in raw:
        if c.isalnum() or c == "_":
            cur.append(c)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def fts_query(raw):
    """src/store/fts.rs fts_query(): every token quoted as a PREFIX term."""
    return " ".join(f'"{t}"*' for t in fts_tokens(raw))


def build_fts(bodies, tokenize="porter unicode61"):
    db = sqlite3.connect(":memory:")
    db.execute(f"CREATE VIRTUAL TABLE chunks_fts USING fts5(body, tokenize='{tokenize}')")
    db.executemany(
        "INSERT INTO chunks_fts(rowid, body) VALUES (?, ?)",
        [(i + 1, b) for i, b in enumerate(bodies)],
    )
    return db


def static_hits(potion, query_vec, bodies, depth):
    """Top-`depth` by potion cosine: sort desc, tie-break on ascending chunk index.

    `np.argsort(-cos, kind='stable')` gives exactly the Rust sort's
    `.then(a.0.cmp(&b.0))` for equal scores.
    """
    import numpy as np

    ids = potion.encode_batch(bodies)
    vecs = potion.embed_batch_ids(ids)
    cos = vecs @ query_vec
    order = np.argsort(-cos, kind="stable")[:depth]
    return [(int(i), float(cos[i])) for i in order]


def bm25_hits(db, query, quota):
    """Top-`quota` lexical hits as 0-based chunk ordinals, best first."""
    if quota <= 0:
        return []
    fq = fts_query(query)
    if not fq:
        return []
    try:
        rows = db.execute(
            "SELECT rowid - 1, -bm25(chunks_fts) FROM chunks_fts "
            "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
            (fq, quota),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [(int(r[0]), float(r[1])) for r in rows]


def union(static, lex, cap=UNION_CAP):
    """static first, then BM25, dedupe, cap — src/quick/mod.rs:556-570."""
    seen, order = set(), []
    for i, _ in static:
        if i not in seen:
            seen.add(i)
            order.append(i)
    for i, _ in lex:
        if i not in seen and len(order) < cap:
            seen.add(i)
            order.append(i)
    return order[:cap]


def candidates(potion, query, bodies, db, tokenize_label=""):
    p = plan(query)
    qv = potion.embed_ids(potion.encode(query))
    st = static_hits(potion, qv, bodies, p["static_depth"])
    lex = bm25_hits(db, query, p["bm25_quota"])
    return {
        "plan": p,
        "static": st,
        "lex": lex,
        "union": union(st, lex, p["union_cap"]),
        "tokenize": tokenize_label,
    }


def corpus_chunks(root):
    """Walk `root` like quick's retain_tree: sorted walk, UTF-8 strict, chunk."""
    from egr_chunker import chunk

    out = []
    for dirpath, dirnames, files in sorted(os.walk(root)):
        dirnames.sort()
        for name in sorted(files):
            p = os.path.join(dirpath, name)
            try:
                text = open(p, encoding="utf-8", errors="strict").read()
            except (UnicodeDecodeError, OSError):
                continue  # quick counts these as non_utf8/failed and skips
            for s, e, body in chunk(text):
                out.append({"path": os.path.abspath(p), "start": s, "end": e, "body": body})
    return out


def cap_paths(rows, per_file=1):
    """src/quick/mod.rs cap_paths: STRICT per-file cap, later rows DROPPED."""
    if per_file <= 0:
        return rows
    seen, kept = {}, []
    for r in rows:
        n = seen.get(r["path"], 0)
        if n < per_file:
            seen[r["path"]] = n + 1
            kept.append(r)
    return kept


def shortest_rank(order_ranks, targets):
    """Best (smallest) 1-based rank among the expected-file rows, or None."""
    best = None
    for pos, path in enumerate(order_ranks, 1):
        if os.path.basename(path) in targets:
            best = pos
            break
    return best
