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

from tests.clihelpers import CliResult, run_cli

REPO = Path(__file__).resolve().parent.parent
FIXTURE = REPO / "tests" / "fixtures"
SEARCH_FIXTURE = FIXTURE / "search"
GOLDEN = FIXTURE / "search_cli" / "oracle2_10.json"
PROBE_QUERIES = REPO / "probe" / "queries.tsv"
EGR_BIN = os.environ.get("EGR_BIN")
ORACLE_INDEX = Path(os.environ.get("EGR_ORACLE_INDEX", "/tmp/opencode/oracle2/idx"))

RETRIEVAL_FIELDS = ("rank", "path", "line", "line_end", "legs", "cosine", "bm25", "rrf")
FRESHNESS_FIELDS = ("stale", "indexed_mtime")

#: The oracle's `timings_ms` key set, in its order. A stage that did not run
#: reports 0; a MISSING key is the regression this pins.
TIMINGS_KEYS = [
    "embedder_load",
    "session_load",
    "tokenizer_load",
    "store_open",
    "query_embed",
    "vector_scan",
    "lexical",
    "resolve",
    "daemon",
    "fallback_pages",
    "via_daemon",
    "total",
]


def _clean_env() -> dict[str, str]:
    """The caller's environment minus the knobs that would change the answer."""
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    for key in ("EGR_EMBEDDER", "EGR_INFER_RUNTIME", "EGR_SOCKET", "EGR_NO_DAEMON"):
        env.pop(key, None)
    return env


def _run_python(
    args: list[str], root: Path, *, env_extra: dict[str, str] | None = None
) -> CliResult:
    """The port, in process (``_clean_env`` is applied by ``run_cli``)."""
    return run_cli([*args, "--root", str(root), "--json"], env_extra=env_extra)


def _run_oracle(query: str, root: Path, scope: str | None = None) -> dict:
    env = _clean_env()
    cmd = [str(EGR_BIN), "search", query, "--root", str(root), "--json",
           "--embedder", "stub"]
    if scope is not None:
        cmd += ["--path", scope]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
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
    ours = run_cli(
        ["search", query, "--root", str(ORACLE_INDEX), "--embedder", "stub",
         "--quiet", "--detail", detail],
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


def _run_python_spawned(args: list[str], root: Path) -> subprocess.CompletedProcess[str]:
    """The port through ``python -m pyegr``: argv, process, exit code, bytes.

    Everything else in this file runs in process; this one exists so the module
    entry point (``pyegr/__main__.py``) and the real stdout/exit contract keep a
    witness. One spawn of ~0.15 s, deliberately.
    """
    env = _clean_env()
    return subprocess.run(
        [sys.executable, "-m", "pyegr", *args, "--root", str(root), "--json"],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        env=env,
        timeout=180,
    )


def test_unindexed_root_fails_without_creating_state(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    proc = _run_python_spawned(["search", "token", "--embedder", "stub"], root)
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


def test_path_scope_that_vanished_is_empty_with_a_warning(tmp_path: Path) -> None:
    """S8: a scope that does not exist is a warning plus `results: []`, exit 0."""
    root = tmp_path / "tree"
    shutil.copytree(SEARCH_FIXTURE / "index", root / "egr")
    proc = _run_python(
        ["search", "token", "--embedder", "stub", "--path", "nope/missing"], root
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    assert payload["results"] == []
    assert payload["files"] == 0
    assert list(payload["timings_ms"]) == TIMINGS_KEYS
    assert "--path nope/missing not accessible" in proc.stderr


def test_path_scope_outside_the_root_is_empty_not_an_error(tmp_path: Path) -> None:
    """An existing scope outside the root scopes to nothing: exit 0, `[]`."""
    root = tmp_path / "tree"
    shutil.copytree(SEARCH_FIXTURE / "index", root / "egr")
    proc = _run_python(
        ["search", "token", "--embedder", "stub", "--path", "/etc"], root
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    assert payload["results"] == []
    assert payload["files"] == 0
    assert "warning" not in proc.stderr


@needs_index
def test_path_scope_restricts_both_legs_and_keeps_the_order() -> None:
    """A directory scope returns only descendants, in the unscoped order.

    The gate on the real 790-chunk index: compare the scoped run against the
    unscoped one filtered to the scope. A re-ranking would disagree on order.
    """
    scope = ORACLE_INDEX.parent / "src" / "quick"
    assert scope.is_dir(), f"no {scope} to scope to"
    query = "socket daemon model"
    every = _run_python(["search", query, "--embedder", "stub", "--k", "100"], ORACLE_INDEX)
    scoped = _run_python(
        ["search", query, "--embedder", "stub", "--k", "100", "--path", str(scope)],
        ORACLE_INDEX,
    )
    assert every.returncode == 0 and scoped.returncode == 0, (every.stderr, scoped.stderr)
    all_hits = json.loads(every.stdout)["results"]
    some_hits = json.loads(scoped.stdout)["results"]
    assert some_hits, "the scope must contain chunks"
    assert all(hit["path"].startswith(str(scope) + "/") for hit in some_hits)
    expected = [
        hit["path"] for hit in all_hits if hit["path"].startswith(str(scope) + "/")
    ]
    assert [hit["path"] for hit in some_hits][: len(expected)] == expected


@needs_index
def test_path_scope_single_file_and_directory_differ_by_exact_match() -> None:
    """A FILE scope names one path; a DIRECTORY scope names its subtree."""
    directory = ORACLE_INDEX.parent / "src" / "commands"
    assert directory.is_dir(), f"no {directory} to scope to"
    query = "socket daemon model"
    by_dir = _run_python(
        ["search", query, "--embedder", "stub", "--k", "100", "--path", str(directory)],
        ORACLE_INDEX,
    )
    by_file = _run_python(
        [
            "search", query, "--embedder", "stub", "--k", "100",
            "--path", str(directory / "search.rs"),
        ],
        ORACLE_INDEX,
    )
    assert by_dir.returncode == 0 and by_file.returncode == 0
    dir_paths = {hit["path"] for hit in json.loads(by_dir.stdout)["results"]}
    file_paths = {hit["path"] for hit in json.loads(by_file.stdout)["results"]}
    assert file_paths == {str(directory / "search.rs")}
    assert file_paths <= dir_paths
    assert len(dir_paths) > 1, "a directory scope must span more than one file here"


@needs_index
@needs_binary
def test_path_scope_matches_a_live_oracle_run() -> None:
    scope_dir = ORACLE_INDEX.parent / "src"
    assert scope_dir.is_dir(), f"no {scope_dir} to scope to"
    for scope in (str(scope_dir), str(scope_dir / "search.rs")):
        live = _run_oracle("socket daemon model", ORACLE_INDEX, scope)
        proc = _run_python(
            ["search", "socket daemon model", "--embedder", "stub", "--path", scope],
            ORACLE_INDEX,
        )
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        _assert_same(json.loads(proc.stdout), live, freshness=True)


@needs_index
@needs_binary
def test_timings_key_set_matches_a_live_oracle_run() -> None:
    """Key SET and ORDER from the oracle itself, not just from the constant."""
    env = _clean_env()
    live = subprocess.run(
        [str(EGR_BIN), "search", "socket daemon model", "--root", str(ORACLE_INDEX),
         "--json", "--embedder", "stub"],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert live.returncode == 0, live.stderr
    ours = _run_python(["search", "socket daemon model", "--embedder", "stub"], ORACLE_INDEX)
    assert ours.returncode == 0, (ours.stdout, ours.stderr)
    mine = json.loads(ours.stdout)["timings_ms"]
    theirs = json.loads(live.stdout)["timings_ms"]
    assert list(mine) == list(theirs) == TIMINGS_KEYS
    # `via_daemon` legitimately differs: the oracle's stub backend goes through
    # a daemon, and this port's stub needs none (the port reports the truth for
    # its own path rather than copying the oracle's). Values are not the gate;
    # the key set is.


def test_timings_ms_key_set_is_the_oracle_shape(tmp_path: Path) -> None:
    """All 12 keys, always, at every detail level and on a no-result run.

    The set is the contract (SPEC §2.5): a stage that did not run reports 0, so
    "the model did not load" is machine-checkable. A missing key is the bug; a
    zero is a fact.
    """
    root = tmp_path / "tree"
    shutil.copytree(SEARCH_FIXTURE / "index", root / "egr")
    for args in (
        ["search", "token", "--embedder", "stub"],
        ["search", "token", "--embedder", "stub", "--detail", "snippet"],
        ["search", "token", "--embedder", "stub", "--detail", "full"],
        ["search", "zzzqqq", "--embedder", "stub", "--vector-weight", "0"],
        ["search", "token", "--embedder", "stub", "--path", "nope"],
    ):
        proc = _run_python(args, root)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        timings = json.loads(proc.stdout)["timings_ms"]
        assert list(timings) == TIMINGS_KEYS, args
        assert isinstance(timings["via_daemon"], bool)
        assert all(
            isinstance(timings[key], int) for key in TIMINGS_KEYS if key != "via_daemon"
        )
    # A lexical-only run must prove the model did not load and the scan did not
    # run: zeros are the proof, not an omission.
    lexical = json.loads(
        _run_python(
            ["search", "token", "--embedder", "stub", "--vector-weight", "0"], root
        ).stdout
    )["timings_ms"]
    assert lexical["embedder_load"] == 0
    assert lexical["query_embed"] == 0
    assert lexical["vector_scan"] == 0
    assert lexical["lexical"] >= 0
    assert lexical["via_daemon"] is False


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
