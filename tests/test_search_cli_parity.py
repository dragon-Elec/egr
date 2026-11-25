"""`search` end to end: CLI → store → query vector → legs → RRF → render.

Three tiers:

* committed golden + `/tmp/opencode/oracle2/idx` (790 chunks, stub-256, already
  indexed by the Rust binary): the 10-query gate. Paths, lines, order, ``legs``,
  ``bm25`` and ``cosine`` must match the oracle field for field. Skips itself
  when that tree is absent, because the recorded payload carries its absolute
  chunk paths.
* live re-run of the oracle (``$EGR_BIN``), so the golden can never drift from
  the binary while the binary still exists;
* hermetic: the committed 9-chunk fixture index, no binary, no daemon — proving
  the stub path needs neither.

The stub is the model throughout on purpose: hash-seeded vectors are
deterministic and meaningless as quality, which is exactly what a fixture wants.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests" / "fixtures"
SEARCH_FIXTURE = FIXTURE / "search"
GOLDEN = FIXTURE / "search_cli" / "oracle2_10.json"
PROBE_QUERIES = REPO / "probe" / "queries.tsv"
EGR_BIN = os.environ.get("EGR_BIN")
ORACLE_INDEX = Path(os.environ.get("EGR_ORACLE_INDEX", "/tmp/opencode/oracle2/idx"))

RETRIEVAL_FIELDS = ("rank", "path", "line", "line_end", "legs", "cosine", "bm25", "rrf")
FRESHNESS_FIELDS = ("stale", "indexed_mtime")

def _clean_env() -> dict[str, str]:
    """The caller's environment minus the knobs that would change the answer."""
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    for key in ("EGR_EMBEDDER", "EGR_INFER_RUNTIME", "EGR_SOCKET", "EGR_NO_DAEMON"):
        env.pop(key, None)
    return env


def _run_python(args: list[str], root: Path, *, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = _clean_env()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "pyegr", *args, "--root", str(root), "--json"],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        env=env,
        timeout=180,
    )


def _run_oracle(query: str, root: Path) -> dict:
    env = _clean_env()
    proc = subprocess.run(
        [str(EGR_BIN), "search", query, "--root", str(root), "--json",
         "--embedder", "stub"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    payload.pop("timings_ms", None)
    return payload


def _golden() -> dict:
    return json.loads(GOLDEN.read_text())


def _retrieval(payload: dict) -> dict:
    return {
        "query": payload["query"],
        "k": payload["k"],
        "files": payload["files"],
        "suppressed_same_file": payload["suppressed_same_file"],
        "results": [
            {key: hit[key] for key in RETRIEVAL_FIELDS} for hit in payload["results"]
        ],
    }


def _with_freshness(payload: dict) -> dict:
    out = _retrieval(payload)
    out["results"] = [
        {**mine, **{key: hit[key] for key in FRESHNESS_FIELDS if key in hit}}
        for mine, hit in zip(out["results"], payload["results"])
    ]
    return out


def _assert_same(ours: dict, golden: dict, *, freshness: bool) -> None:
    compare = _with_freshness if freshness else _retrieval
    mine, want = compare(ours), compare(golden)
    assert mine["query"] == want["query"]
    assert mine["k"] == want["k"]
    assert mine["files"] == want["files"], f"files for {want['query']!r}"
    assert mine["suppressed_same_file"] == want["suppressed_same_file"]
    assert len(mine["results"]) == len(want["results"]), (
        f"{len(mine['results'])} hits vs {len(want['results'])} for {want['query']!r}"
    )
    for got, expected in zip(mine["results"], want["results"]):
        assert got["rank"] == expected["rank"]
        assert got["path"] == expected["path"], expected["query"] if "query" in expected else ""
        assert got["line"] == expected["line"]
        assert got["line_end"] == expected["line_end"]
        assert got["legs"] == expected["legs"], f"legs at rank {expected['rank']}"
        for key, places in (("cosine", 4), ("bm25", 4), ("rrf", 6)):
            if got[key] is None or expected[key] is None:
                assert got[key] is None and expected[key] is None, (key, got[key], expected[key])
                continue
            assert f"{got[key]:.{places}f}" == f"{expected[key]:.{places}f}", (
                key,
                got[key],
                expected[key],
            )
        if freshness:
            assert got["stale"] == expected["stale"], f"stale at rank {expected['rank']}"
            assert got["indexed_mtime"] == expected["indexed_mtime"]


# ---------------------------------------------------------------------------
# the 10-query gate
# ---------------------------------------------------------------------------


needs_index = pytest.mark.skipif(
    not (ORACLE_INDEX / "egr" / "index.db").is_file(),
    reason=f"no index at {ORACLE_INDEX} (set $EGR_ORACLE_INDEX)",
)
needs_binary = pytest.mark.skipif(
    not EGR_BIN or not Path(str(EGR_BIN)).is_file(),
    reason="set $EGR_BIN to the Rust egr binary for a live oracle run",
)


@needs_index
def test_search_matches_the_committed_golden() -> None:
    for case in _golden()["cases"]:
        proc = _run_python(["search", case["query"], "--embedder", "stub"], ORACLE_INDEX)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        _assert_same(json.loads(proc.stdout), case["result"], freshness=True)


@needs_index
@needs_binary
def test_search_matches_a_live_oracle_run() -> None:
    """Both sides re-run, so a stale golden and a stale port are distinguishable."""
    for case in _golden()["cases"][:5]:
        live = _run_oracle(case["query"], ORACLE_INDEX)
        proc = _run_python(["search", case["query"], "--embedder", "stub"], ORACLE_INDEX)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        ours = json.loads(proc.stdout)
        _assert_same(ours, live, freshness=True)
        _assert_same(ours, case["result"], freshness=True)


@needs_index
@needs_binary
@pytest.mark.parametrize("detail", ["paths", "snippet", "full"])
def test_human_output_matches_the_oracle(detail: str) -> None:
    query = "keeping a session alive without asking the person to sign in again"
    env = _clean_env()
    oracle = subprocess.run(
        [str(EGR_BIN), "search", query, "--root", str(ORACLE_INDEX), "--embedder",
         "stub", "--quiet", "--detail", detail],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert oracle.returncode == 0, oracle.stderr
    ours = subprocess.run(
        [sys.executable, "-m", "pyegr", "search", query, "--root", str(ORACLE_INDEX),
         "--embedder", "stub", "--quiet", "--detail", detail],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        env=env,
        timeout=180,
    )
    assert ours.returncode == 0, ours.stderr
    assert ours.stdout == oracle.stdout


# ---------------------------------------------------------------------------
# hermetic: the committed fixture index
# ---------------------------------------------------------------------------


def test_fixture_index_matches_the_committed_oracle_cases(tmp_path: Path) -> None:
    """No binary and no daemon: the stub has to answer on its own."""
    root = tmp_path / "tree"
    shutil.copytree(SEARCH_FIXTURE / "index", root / "egr")
    cases = json.loads((SEARCH_FIXTURE / "expected.json").read_text())["cases"]
    for case in cases:
        args = [
            "search",
            case["query"],
            "--embedder",
            "stub",
            "--k",
            str(case["k"]),
            "--per-file",
            str(case["per_file"]),
            "--detail",
            case["detail"],
            "--vector-weight",
            str(case["vector_weight"]),
            "--lexical-weight",
            str(case["lexical_weight"]),
        ]
        # A socket path nothing listens on: if `search` touched the daemon for
        # the stub, this would fail instead of answering.
        proc = _run_python(args, root, env_extra={"EGR_SOCKET": str(tmp_path / "absent.sock")})
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        _assert_same(json.loads(proc.stdout), case["result"], freshness=False)


def test_model_family_mismatch_uses_the_swap_gate(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    shutil.copytree(SEARCH_FIXTURE / "index", root / "egr")
    proc = _run_python(["search", "token", "--embedder", "f2llm"], root)
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert "index built with model 'stub-256' dim 256" in payload["error"]["message"]
    assert "refusing to mix" in payload["error"]["message"]
    assert payload["error"]["hint"] == "re-run `egr index --force` to rebuild with the current model"


def test_unindexed_root_fails_without_creating_state(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    proc = _run_python(["search", "token", "--embedder", "stub"], root)
    assert proc.returncode == 1
    assert "not indexed" in json.loads(proc.stdout)["error"]["message"]
    assert not (root / "egr").exists(), "a read must never create <root>/egr/"


def test_empty_query_is_rejected_before_the_index(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    proc = _run_python(["search", "   ", "--embedder", "stub"], root)
    assert proc.returncode == 1
    assert "empty query" in json.loads(proc.stdout)["error"]["message"]


def test_lexical_only_search_needs_no_vector(tmp_path: Path) -> None:
    """`--vector-weight 0` must skip the query embedding entirely (§9.8 cost)."""
    root = tmp_path / "tree"
    shutil.copytree(SEARCH_FIXTURE / "index", root / "egr")
    args = ["search", "token", "--embedder", "stub", "--vector-weight", "0",
            "--lexical-weight", "1"]
    proc = _run_python(args, root)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    assert all(hit["legs"]["vector"] is None for hit in payload["results"])
    assert all(hit["cosine"] is None for hit in payload["results"])


def test_snippet_detail_is_wired_and_locates_a_line(tmp_path: Path) -> None:
    """`--detail snippet` emits `match`, never `body`, and `match.line` is a
    line of the chunk it belongs to (`line` is the chunk start)."""
    root = tmp_path / "tree"
    shutil.copytree(SEARCH_FIXTURE / "index", root / "egr")
    proc = _run_python(
        ["search", "USB disconnect", "--embedder", "stub", "--detail", "snippet"], root
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    assert payload["results"], "the fixture must answer this query"
    for hit in payload["results"]:
        assert "body" not in hit
        match = hit["match"]
        assert list(match) == [
            "line",
            "text",
            "synthetic",
            "locator",
            "quote",
            "quote_truncated",
        ]
        assert hit["line"] <= match["line"] <= hit["line_end"]
        assert match["synthetic"] is (match["locator"] == "preview")
        if match["locator"] == "preview":
            assert match["quote"] is None
        else:
            assert isinstance(match["quote"], str)


def test_no_results_is_the_documented_success_shape(tmp_path: Path) -> None:
    """Exit 0 with `results: []`, never the bare text `no results` in JSON."""
    root = tmp_path / "tree"
    shutil.copytree(SEARCH_FIXTURE / "index", root / "egr")
    proc = _run_python(
        ["search", "zzzqqq", "--embedder", "stub", "--vector-weight", "0"], root
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    assert payload["results"] == []
    assert payload["files"] == 0
    assert payload["suppressed_same_file"] == 0
