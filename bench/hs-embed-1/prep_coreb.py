#!/usr/bin/env python3
"""Extract CoREB v2603 T2C (queries, qrels, code corpus) to one JSON payload.

Same payload shape as bench/bekko-embedding-v1/gate-results/prep_coreb.py so the
scoring code and ids are identical across model lanes. Reads parquet through
pyarrow (system python has pyarrow 26, no pandas; the bekko lane needed a venv
for pandas and that venv is gone).

Idempotent: skips when the JSON is newer than the parquets.

Usage: python3 bench/hs-embed-1/prep_coreb.py
"""
import json
import os

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(REPO, "bench/coreb/release_v2603")
OUT = os.path.join(HERE, "coreb_v2603.json")


def qfile(name: str) -> str:
    return os.path.join(DATA, f"{name}-release_v2603-00000-of-00001.parquet")


def rows(name: str) -> list[dict]:
    return pq.read_table(qfile(name)).to_pylist()


def main() -> None:
    names = ("text2code_queries", "text2code_qrels", "code_corpus")
    if os.path.exists(OUT) and all(
        os.path.getmtime(OUT) > os.path.getmtime(qfile(n)) for n in names
    ):
        print(f"{OUT} up to date; skipping")
        return
    q = rows("text2code_queries")
    qr = rows("text2code_qrels")
    c = rows("code_corpus")
    payload = {
        "queries": [
            {
                "query_id": r["query_id"],
                "query": str(r["query"]),
                "sub_query_type": r["sub_query_type"],
            }
            for r in q
        ],
        "qrels": [
            {"query_id": r["query_id"], "doc_id": r["doc_id"], "relevance": int(r["relevance"])}
            for r in qr
        ],
        "corpus": [{"code_id": str(r["code_id"]), "code": str(r["code"])} for r in c],
    }
    print(
        f"extracted {len(payload['queries'])} queries, {len(payload['qrels'])} qrels, "
        f"{len(payload['corpus'])} docs"
    )
    # schema check: the query column must carry real text (bekko lane caught a
    # wrong column producing the literal string "semantic").
    first = payload["queries"][0]["query"]
    print("first parsed query:", repr(first[:80]))
    assert first.strip() and first != "semantic", "query column is wrong - aborting"
    json.dump(payload, open(OUT, "w"))
    print("wrote", OUT, os.path.getsize(OUT), "B")


if __name__ == "__main__":
    main()
