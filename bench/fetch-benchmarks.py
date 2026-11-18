#!/usr/bin/env python3
"""Fetch the retrieval benchmarks that matter for static-model evaluation.

Two families, chosen because they are the axes egr's static seat is actually
paid for and because nothing we held reproduced a published number:

  general PC use  — NanoBEIR (zeta-alpha-ai), 13 tasks, the exact set the
                    bekko-static blog reports NanoBEIR-en on. Nano versions are
                    stratified subsets of BEIR, small enough to run repeatedly.
  code            — CoIR (CoIR-Retrieval) per-task datasets, the benchmark
                    potion-code-16M-v2 reports its CoIR AVG on.

Every file is size-checked before download. Anything whose total exceeds
HARD_CAP_MB is skipped and named, never silently half-pulled.

Layout mirrors the existing bench/ convention (bench/coreb, bench/cosqa):
    bench/nanobeir/<Task>/{corpus,qrels,queries}/...
    bench/coir/<task>/{qrels,queries-corpus}/...
"""
import json
import os
import sys
import urllib.request

HARD_CAP_MB = 100
ROOT = os.path.dirname(os.path.abspath(os.path.dirname(__file__)))
OUT = os.path.join(ROOT, "bench")
BASE = "https://huggingface.co/datasets/{ds}/resolve/main/{path}"

NANO = [
    "NanoArguAna", "NanoClimateFEVER", "NanoDBPedia", "NanoFEVER",
    "NanoFiQA2018", "NanoHotpotQA", "NanoMSMARCO", "NanoNFCorpus", "NanoNQ",
    "NanoQuoraRetrieval", "NanoSCIDOCS", "NanoSciFact", "NanoTouche2020",
]

# CoIR tasks as (slug, suffix) pairs — qrels are the scoring side, and we already
# hold cosqa + stackoverflow-qa queries/corpus under bench/, so those are only
# pulled for qrels when missing.
COIR = [
    "apps", "synthetic-text2sql", "codetrans-dl", "codetrans-contest",
    "CodeSearchNet-go", "CodeSearchNet-java", "CodeSearchNet-javascript",
    "CodeSearchNet-php", "CodeSearchNet-ruby",
]


def tree(ds):
    url = f"https://huggingface.co/api/datasets/{ds}/tree/main?recursive=true"
    with urllib.request.urlopen(url, timeout=45) as r:
        return [x for x in json.load(r) if x.get("type") == "file"]


def human(n):
    return f"{n / 1048576:.2f} MB"


def size_of(ds):
    try:
        return sum(x.get("size", 0) for x in tree(ds))
    except Exception as e:
        print(f"    size probe failed for {ds}: {e}")
        return 0


def fetch(ds, dest):
    files = tree(ds)
    if not files:
        print(f"    {ds}: no files")
        return 0
    got = 0
    for f in files:
        path = f["path"]
        if path.startswith(".") or path == "README.md":
            continue
        local = os.path.join(dest, path)
        os.makedirs(os.path.dirname(local), exist_ok=True)
        if os.path.exists(local) and os.path.getsize(local) == f.get("size", -1):
            got += f.get("size", 0)
            continue
        url = BASE.format(ds=ds, path=path)
        try:
            urllib.request.urlretrieve(url, local)
            got += os.path.getsize(local)
        except Exception as e:
            print(f"    FAIL {ds}/{path}: {e}")
    return got


def main():
    skipped = []
    total = 0

    print("=== NanoBEIR (general PC use, 13 tasks)")
    for t in NANO:
        ds = f"zeta-alpha-ai/{t}"
        mb = size_of(ds) / 1048576
        if mb > HARD_CAP_MB:
            skipped.append((ds, mb))
            print(f"  SKIP {t:<20} {mb:6.1f} MB  (> cap)")
            continue
        dest = os.path.join(OUT, "nanobeir", t)
        n = fetch(ds, dest)
        total += n
        print(f"  {t:<20} {human(n):>10}")

    print("\n=== CoIR (code)")
    for t in COIR:
        pair = [f"CoIR-Retrieval/{t}-qrels", f"CoIR-Retrieval/{t}-queries-corpus"]
        mb = sum(size_of(d) for d in pair) / 1048576
        if mb > HARD_CAP_MB:
            skipped.append((t, mb))
            print(f"  SKIP {t:<26} {mb:6.1f} MB  (> cap)")
            continue
        n = 0
        for d in pair:
            suffix = d.rsplit("-", 1)[-1]
            dest = os.path.join(OUT, "coir", t, suffix)
            n += fetch(d, dest)
        total += n
        print(f"  {t:<26} {human(n):>10}")

    # SO-QA qrels: we hold queries+corpus but not the qrels, so the task cannot
    # be scored today. 0.18 MB and it closes that gap.
    print("\n=== qrels only (tasks whose data we already hold)")
    for ds in ("CoIR-Retrieval/stackoverflow-qa-qrels", "CoIR-Retrieval/cosqa-qrels"):
        n = fetch(ds, os.path.join(OUT, "coir-qrels", ds.rsplit("/", 1)[-1]))
        total += n
        print(f"  {ds.rsplit('/',1)[-1]:<34} {human(n):>10}")

    print(f"\n=== fetched {human(total)}")
    if skipped:
        print("=== skipped over cap:")
        for name, mb in skipped:
            print(f"  {name:<34} {mb:6.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
