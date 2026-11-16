#!/usr/bin/env python
"""Pre-extract CoREB v2603 T2C to plain JSON so the model venv (onnxruntime +
tokenizers, no pandas) can consume it. Idempotent: skips if the JSON exists and
is newer than the parquets. Run with the parquet venv:
  /tmp/opencode/parquet-venv/bin/python prep_coreb.py
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = "/media/ray/data/maintainance/basic-RE/egr"
DATA = f"{EGR}/bench/coreb/release_v2603"
OUT = f"{HERE}/coreb_v2603.json"


def qfile(name):
    return f"{DATA}/{name}-release_v2603-00000-of-00001.parquet"


def main():
    if os.path.exists(OUT) and all(os.path.getmtime(OUT) > os.path.getmtime(qfile(n))
                                   for n in ("text2code_queries", "text2code_qrels", "code_corpus")):
        print(f"{OUT} up to date; skipping")
        return
    q = pd.read_parquet(qfile("text2code_queries"))
    qr = pd.read_parquet(qfile("text2code_qrels"))
    c = pd.read_parquet(qfile("code_corpus"))
    payload = {
        "queries": [{"query_id": r.query_id, "query": str(r.query), "sub_query_type": r.sub_query_type}
                    for r in q.itertuples()],
        "qrels": [{"query_id": r.query_id, "doc_id": r.doc_id, "relevance": int(r.relevance)}
                  for r in qr.itertuples()],
        "corpus": [{"code_id": str(r.code_id), "code": str(r.code)} for r in c.itertuples()],
    }
    print(f"extracted {len(payload['queries'])} queries, {len(payload['qrels'])} qrels, "
          f"{len(payload['corpus'])} docs")
    json.dump(payload, open(OUT, "w"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
