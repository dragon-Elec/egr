#!/usr/bin/env python3
"""One measurement arm: 50 real `egr quick --json` subprocesses, one per query.

Deliberately NOT `set -e`: a failed query is a recorded failure, not a killed
sweep (AGENTS.md harness discipline). Exit codes are checked per run, stderr is
kept in a file, and the first record is printed for eyeballing BEFORE the loop
commits to 50.
"""
import json, os, subprocess, sys, time

BIN = "/media/ray/data/scratch/egr-slice-target/release/egr"
ROOT = "/media/ray/data/maintainance/basic-RE/egr"
CORPUS = os.path.join(ROOT, "probe/corpus")
TSV = os.path.join(ROOT, "probe/queries.tsv")


def rows():
    out = []
    for line in open(TSV):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        parts = line.split("\t")
        assert len(parts) == 4, f"schema: {parts!r}"
        stratum, cat, query, expect = parts
        out.append((stratum, cat, query, [a for a in expect.split("|") if a]))
    return out


def run_one(query, judge, slice_words, daemon):
    cmd = ["/usr/bin/time", "-f", "%M %e", BIN, "quick", "--json", query, CORPUS,
           "--k", "10", "--judge", judge]
    if slice_words is not None:
        cmd += ["--rerank-slice-words", str(slice_words)]
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    env["EGR_QUIET"] = "1"
    # The truncation proof depends on refusal being fatal: an inherited
    # "allow" would turn a cut pair into a silent success and this harness
    # would report exit0 for a run that lost text.
    env.pop("EGR_ALLOW_TRUNCATION", None)
    if daemon:
        env.pop("EGR_NO_DAEMON", None)
    else:
        env["EGR_NO_DAEMON"] = "1"
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)


def main():
    judge, slice_words, daemon, out_path, err_path = sys.argv[1:6]
    slice_words = None if slice_words == "-" else int(slice_words)
    daemon = daemon == "daemon"
    rs = rows()
    print(f"# {len(rs)} queries: judge={judge} slice={slice_words} daemon={daemon}",
          file=sys.stderr)

    # DRY RUN: one query, and LOOK at the record before the other 49.
    s, c, q, alts = rs[0]
    p = run_one(q, judge, slice_words, daemon)
    assert p.returncode == 0, f"dry run FAILED rc={p.returncode}\n{p.stderr[-800:]}"
    o = json.loads(p.stdout)
    print(f"# DRY RUN idx0 rank={[r['path'].rsplit('/',1)[-1] for r in o['results']].index(alts[0])+1 if alts[0] in [r['path'].rsplit('/',1)[-1] for r in o['results']] else 0} "
          f"judge={o.get('judge')} mode={o.get('mode')} "
          f"timings={o['timings_ms']}", file=sys.stderr)

    fails = []
    with open(out_path, "w") as fh, open(err_path, "w") as eh:
        fh.write("idx\tstratum\trank\ttotal_ms\tjudge_load_ms\tscore_ms\trss_mb\t"
                 "truncated\tvia_daemon\tquery\texpected\n")
        for i, (strat, cat, query, alts) in enumerate(rs):
            t0 = time.time()
            try:
                p = run_one(query, judge, slice_words, daemon)
            except subprocess.TimeoutExpired:
                fails.append((i, query, "timeout"))
                eh.write(f"--- idx {i} TIMEOUT: {query}\n")
                continue
            if p.returncode != 0:
                fails.append((i, query, f"rc={p.returncode}"))
                eh.write(f"--- idx {i} rc={p.returncode}: {query}\n{p.stderr}\n")
                continue
            eh.write(f"--- idx {i} ({time.time()-t0:.2f}s) {query}\n{p.stderr}\n")
            try:
                o = json.loads(p.stdout)
            except Exception as e:
                fails.append((i, query, f"json: {e}"))
                continue
            paths = [r["path"].rsplit("/", 1)[-1] for r in o["results"]]
            rank = min([paths.index(a) + 1 for a in alts if a in paths], default=0)
            t = o["timings_ms"]
            # `/usr/bin/time` writes its line to stderr; the LAST line is the
            # one it owns because egr's own stderr was written before it exits.
            mem = ""
            for line in reversed(p.stderr.strip().splitlines()):
                bits = line.split()
                if len(bits) == 2 and bits[0].isdigit():
                    mem = bits[0]
                    break
            # `quick`'s JSON carries NO `truncated` field (the embedder arms
            # report it, `quick` does not), so this column records the only
            # evidence the CLI actually gives: a zero exit code, which is
            # reachable ONLY if `limits::enforce_truncated` did not fire.
            # `EGR_ALLOW_TRUNCATION` is stripped from the env above, so an
            # over-long pair is a hard refusal, not a silent cut. The gate is
            # proven armed separately (REPORT.md: EGR_MAX_TOKENS=64 refuses).
            truncated = "exit0" if p.returncode == 0 else f"rc{p.returncode}"
            fh.write(f"{i}\t{strat}\t{rank}\t{t['total']}\t{t['judge_load']}\t"
                     f"{t['rerank']-t['judge_load']}\t{int(mem)/1024:.0f}\t"
                     f"{truncated}\t{t['via_daemon']}\t{query}\t{'|'.join(alts)}\n")
            fh.flush()
    print(f"# done: {len(rs)-len(fails)} ok, {len(fails)} failed -> {out_path}", file=sys.stderr)
    for f in fails:
        print("# FAIL", f, file=sys.stderr)
    return 0 if not fails else 1


sys.exit(main())
