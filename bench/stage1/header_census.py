#!/usr/bin/env python3
"""How much of a corpus can a symbol header even reach? (E0.3, sized for E2.1.)

Walks a tree with the SAME `walk.collect_files` / `walk.indexable` the product
uses, chunks with the SAME chunker, and asks `symbol_header.FileScopes` for each
chunk's header. Prints a tally per corpus, per language and per reason, so a
null arm can be named as "the corpus has no mid-scope chunks" instead of being
retried.

    python3 bench/stage1/header_census.py --root probe/corpus
    python3 bench/stage1/header_census.py --root /tmp/opencode/stage1/coreb-tree \
        --json bench/stage1/results/header-census-coreb.json

The `--imports` flag measures the `symbol+imports` arm's reach: chunks whose
header is ONLY imports (no enclosing scope) count as covered there and as
`no_scope` in the plain arm.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from pyegr import walk  # noqa: E402
from pyegr.chunker import chunk  # noqa: E402
from pyegr.symbol_header import REASONS, FileScopes, spec_for  # noqa: E402


def census(root: str, imports: bool) -> dict[str, object]:
    target = walk.canonical(Path(root))
    stats = walk.FileStats()
    reasons: collections.Counter[str] = collections.Counter()
    by_lang: collections.Counter[str] = collections.Counter()
    covered_lang: collections.Counter[str] = collections.Counter()
    n_chunks = 0
    n_files = 0
    headers: dict[str, str] = {}
    for path in walk.collect_files(target, target, stats, False):
        loaded = walk.indexable(path, stats)
        if loaded is None:
            continue
        text, _meta = loaded
        n_files += 1
        ext = str(path).rsplit(".", 1)[-1].lower()
        lang = ext if spec_for(str(path)) is not None else "(none)"
        scopes, why = FileScopes.open(text, str(path))
        for c in chunk(text):
            n_chunks += 1
            by_lang[lang] += 1
            if scopes is None:
                reasons[why] += 1
                continue
            h = scopes.chain(c.start_line, c.text, imports=imports)
            reasons[h.reason] += 1
            if h.lines:
                covered_lang[lang] += 1
                headers.setdefault(str(path), h.text)
    return {
        "root": str(target),
        "files": n_files,
        "chunks": n_chunks,
        "with_header": sum(covered_lang.values()),
        "chunks_by_lang": dict(sorted(by_lang.items())),
        "with_header_by_lang": dict(sorted(covered_lang.items())),
        "reasons": {r: reasons[r] for r in REASONS if reasons[r]},
        "sample_headers": dict(list(headers.items())[:12]),
        "walk_failed": stats.failed,
        "walk_skips": stats.skip_summary(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--imports", action="store_true",
                    help="count the symbol+imports arm (imports-only headers count)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    result = census(args.root, args.imports)
    print(json.dumps(result, indent=1))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
    n = int(result["chunks"])  # type: ignore[arg-type]
    print(f"\n{n and round(100 * int(result['with_header']) / n, 1)}% of chunks "
          f"({result['with_header']}/{n}) can carry a header"
          f"{' (incl. imports-only)' if args.imports else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
