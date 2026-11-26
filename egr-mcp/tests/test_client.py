"""Pytest tests for the egr subprocess client.

These run against the REAL egr binary (resolved via EGR_BIN / PATH / the
built-in fallback) over a throwaway temp root, and need no MCP client
library. A session-scoped fixture builds a tiny corpus once; per-test
roots are fresh copies so destructive tests cannot bleed into each other.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path

import pytest

from egr_mcp.client import (
    BODY_CHAR_LIMIT,
    EgrBinaryMissingError,
    EgrClient,
    EgrCommandError,
    EgrError,
    EgrJsonError,
    EgrTimeoutError,
    EgrUsageError,
    EgrVersionError,
    clamp_k,
    clamp_per_file,
    index_timeout_from_env,
    resolve_binary,
    shape_search_results,
    tail,
)

BIN = None
try:
    BIN = str(resolve_binary())
except EgrBinaryMissingError:
    BIN = None

pytestmark = pytest.mark.skipif(
    BIN is None,
    reason="egr binary not found: set EGR_BIN or place egr on PATH",
)


@pytest.fixture(scope="session")
def corpus() -> Generator[Path, None, None]:
    """Build a one-time corpus of distinct, searchable chunks.

    ``manychunks.md`` deliberately holds many separate indexable chunks in
    ONE file so per-file cap / backfill behaviour can be exercised.
    """
    root = Path(
        subprocess.run(
            ["mktemp", "-d", "/tmp/opencode/egrtests.XXXXXX"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    files = {
        "bm25.md": "BM25 scoring ranks documents by term frequency and inverse document frequency.\n",
        "main.rs": 'fn main() { println!("hello rust world"); }\n',
        "embeddings.md": "Embeddings map text into a dense vector space for semantic similarity.\n",
        "vectors.txt": "Vector search compares dense embeddings with cosine similarity.\n",
    }
    for name, text in files.items():
        (root / name).write_text(text)
    # One file with many distinct chunks: each block is padded past the
    # chunk size threshold (~2000 chars) so egr cannot merge them.
    blocks = []
    for i in range(12):
        filler = f"filler line {i} x" * 12  # ~200 chars per filler line
        body = "\n".join(filler for _ in range(12))  # ~2400 chars
        blocks.append(
            f"Block {i}: alpha topic {i} with omega tail {i}.\n{body}\n"
        )
    (root / "manychunks.md").write_text("\n".join(blocks))
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture()
def client(corpus: Path, tmp_path: Path) -> EgrClient:
    """A client whose default root is a fresh copy of the corpus, indexed."""
    workdir = tmp_path / "root"
    shutil.copytree(corpus, workdir)
    client = EgrClient(root=workdir)
    summary = client.index(path=str(workdir))
    assert summary["files_updated"] == 5
    return client


# ----------------------------------------------------------------------
# Pure helper functions
# ----------------------------------------------------------------------


class TestHelpers:
    def test_clamp_k_bounds(self) -> None:
        assert clamp_k(0) == 1
        assert clamp_k(-5) == 1
        assert clamp_k(1) == 1
        assert clamp_k(50) == 50
        assert clamp_k(100) == 100
        assert clamp_k(101) == 100
        assert clamp_k(10_000) == 100

    def test_clamp_per_file(self) -> None:
        assert clamp_per_file(0) == 0
        assert clamp_per_file(-3) == 0
        assert clamp_per_file(1) == 1
        assert clamp_per_file(3) == 3
        assert clamp_per_file(500) == 100

    def test_tail_short_passthrough(self) -> None:
        assert tail("short") == "short"

    def test_tail_limits_to_last_2000(self) -> None:
        text = "x" * 5000
        result = tail(text)
        assert len(result) == 2000
        assert result == "x" * 2000

    def test_index_timeout_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("EGR_MCP_INDEX_TIMEOUT", raising=False)
        assert index_timeout_from_env() == 1800.0
        monkeypatch.setenv("EGR_MCP_INDEX_TIMEOUT", "60")
        assert index_timeout_from_env() == 60.0
        monkeypatch.setenv("EGR_MCP_INDEX_TIMEOUT", "not-a-number")
        assert index_timeout_from_env() == 1800.0
        monkeypatch.setenv("EGR_MCP_INDEX_TIMEOUT", "-1")
        assert index_timeout_from_env() == 1800.0

    def test_shape_snippet_drops_rrf_and_score(self) -> None:
        raw = {
            "query": "q",
            "k": 10,
            "files": 2,
            "suppressed_same_file": 1,
            "results": [
                {
                    "rank": 1,
                    "score": 1.0,  # legacy key: must not survive shaping
                    "rrf": 0.016393,  # removed key: must not survive shaping
                    "path": "/a",
                    "line": 1,
                    "line_end": 5,
                    "stale": "fresh",
                    "indexed_mtime": 1700000000,
                    "legs": {"vector": 1, "lexical": None},
                    "cosine": 0.17,
                    "bm25": None,
                    "match": {"line": 3, "text": "alpha", "synthetic": True,
                              "locator": "preview",
                              "quote": "alpha line", "quote_truncated": False},
                    "surprise_addition": {"x": 1},  # additive key: absorbed
                },
            ],
        }
        shaped = shape_search_results(raw, 10, "snippet")
        r0 = shaped["results"][0]
        assert "rrf" not in r0 and "score" not in r0
        assert "surprise_addition" not in r0
        assert r0["line_end"] == 5
        # Freshness is passed through verbatim, not defaulted.
        assert r0["stale"] == "fresh"
        assert r0["indexed_mtime"] == 1700000000
        assert r0["legs"] == {"vector": 1, "lexical": None}
        assert r0["match"] == {"line": 3, "text": "alpha", "synthetic": True,
                               "locator": "preview",
                               "quote": "alpha line", "quote_truncated": False}
        assert shaped["files"] == 2
        assert shaped["suppressed_same_file"] == 1

    def test_shape_carries_timings_verbatim(self) -> None:
        """``search`` exposes the binary's ``timings_ms`` as ``timings`` — the
        same pass-through ``quick`` gets, from the same helper, so the two
        tools cannot drift."""
        raw = {
            "query": "q",
            "k": 1,
            "timings_ms": {
                "query_embed": 4,
                "vector_scan": 0,
                "daemon": 4,
                "total": 5,
            },
            "results": [],
        }
        shaped = shape_search_results(raw, 1, "paths")
        assert shaped["timings"] == raw["timings_ms"]
        assert "timings_ms" not in shaped

    def test_shape_paths_omits_match_and_body(self) -> None:
        raw = {
            "query": "q",
            "k": 5,
            "results": [
                {
                    "rank": 1, "path": "/a", "line": 1, "line_end": 4,
                    "stale": "changed", "indexed_mtime": 1700000001,
                    "legs": {"vector": None, "lexical": 2}, "cosine": None,
                    "bm25": 1.5, "match": {"line": 2, "text": "t", "synthetic": False},
                    "body": "should not appear",
                },
            ],
        }
        shaped = shape_search_results(raw, 5, "paths")
        r0 = shaped["results"][0]
        assert "match" not in r0 and "body" not in r0 and "truncated" not in r0
        # ...but freshness survives at EVERY detail level, `paths` included.
        assert r0["stale"] == "changed"
        assert r0["indexed_mtime"] == 1700000001

    def test_shape_stale_absent_is_none_not_fresh(self) -> None:
        """An older binary omits ``stale``. The wrapper must not invent
        freshness — absent must read as ``None`` (unknown to the wrapper),
        never as ``"fresh"``."""
        raw = {
            "query": "q",
            "k": 1,
            "results": [
                {"rank": 1, "path": "/a", "line": 1, "line_end": 1,
                 "legs": {"vector": 1, "lexical": None}, "cosine": 0.5, "bm25": None},
            ],
        }
        shaped = shape_search_results(raw, 1, "paths")
        assert shaped["results"][0]["stale"] is None
        assert shaped["results"][0]["indexed_mtime"] is None

    def test_shape_full_includes_body_and_truncation_flag(self) -> None:
        raw = {
            "query": "q",
            "k": 5,
            "results": [
                {"rank": 1, "path": "/a", "line": 1, "line_end": 2,
                 "legs": {"vector": 1, "lexical": 1}, "cosine": 0.5, "bm25": 1.0,
                 "body": "y" * 3000, "match": {"line": 1, "text": "t", "synthetic": False}},
                {"rank": 2, "path": "/b", "line": 2, "line_end": 3,
                 "legs": {"vector": None, "lexical": 1}, "cosine": None, "bm25": 2.0,
                 "body": "short"},
                {"rank": 3, "path": "/c", "line": 3, "line_end": 4,
                 "legs": {"vector": 2, "lexical": None}, "cosine": 0.1, "bm25": None},
            ],
        }
        shaped = shape_search_results(raw, 5, "full")
        r0, r1, r2 = shaped["results"]
        assert r0["truncated"] is True
        assert len(r0["body"]) == BODY_CHAR_LIMIT == 2000
        assert r1["truncated"] is False
        assert "truncated" not in r2 and "body" not in r2

    def test_shape_no_results_quirk(self) -> None:
        shaped = shape_search_results({"no_results": True}, 10, "snippet")
        assert shaped["results"] == []
        assert "index" in shaped["note"]


# ----------------------------------------------------------------------
# Version floor
# ----------------------------------------------------------------------


class TestVersionFloor:
    def test_version_floor_rejects_old_binary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Point EGR_BIN at a stub that claims egr 0.4.0; per-call search
        must fail with an error naming the floor (0.5.0)."""
        stub = tmp_path / "egr-old"
        stub.write_text("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'egr 0.4.0'; exit 0; fi\necho '{\"error\":{\"message\":\"stub\",\"hint\":\"stub\"}}'\nexit 1\n")
        stub.chmod(0o755)
        monkeypatch.setenv("EGR_BIN", str(stub))
        client = EgrClient(root=tmp_path)
        with pytest.raises(EgrVersionError) as excinfo:
            client.search(query="anything")
        message = excinfo.value.message
        assert "0.4.0" in message, "error must name the found version"
        assert "0.5.0" in message, "error must name the required floor"
        monkeypatch.delenv("EGR_BIN")

    def test_version_floor_accepts_current_binary(self, client: EgrClient) -> None:
        """The real binary (>= 0.5.0) must pass the gate, not raise."""
        version = client.binary_version()
        from egr_mcp.client import check_version

        assert check_version(version) is None


# ----------------------------------------------------------------------
# Binary resolution
# ----------------------------------------------------------------------


class TestBinaryResolution:
    def test_resolve_binary_existing(self) -> None:
        path = resolve_binary()
        assert Path(path).is_file()

    def test_resolve_binary_missing_explicit(self) -> None:
        with pytest.raises(EgrBinaryMissingError, match="EGR_BIN"):
            resolve_binary("/no/such/egr/binary/anywhere")

    def test_resolve_binary_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EGR_BIN", str(resolve_binary()))
        assert Path(resolve_binary()).is_file()


# ----------------------------------------------------------------------
# Live end-to-end against the real binary
# ----------------------------------------------------------------------


class TestEndToEnd:
    def test_index_summary_shape(self, client: EgrClient) -> None:
        summary = client.index(path=str(client.root))  # second run: incremental
        assert summary["files_unchanged"] == 5
        assert summary["files_updated"] == 0
        for key in (
            "root",
            "files_seen",
            "files_updated",
            "files_unchanged",
            "chunks",
            "seconds",
            "model",
            "pruned",
        ):
            assert key in summary

    def test_search_snippet_is_default_and_compact(self, client: EgrClient) -> None:
        """Default call: match on each hit, line_end present, and NO rrf/score
        key anywhere — asserting the absence IS the contract."""
        out = client.search(query="rust main function", k=3)
        assert out["k"] == 3
        assert isinstance(out["results"], list) and out["results"]
        for hit in out["results"]:
            assert "rrf" not in hit, "rrf must be removed from shaped output"
            assert "score" not in hit, "score must be removed from shaped output"
            assert "match" in hit, "default detail=snippet must carry match"
            assert "line_end" in hit
        first = out["results"][0]
        assert first["rank"] == 1
        assert first["path"].endswith("main.rs")

    def test_search_paths_omits_bodies_and_match(self, client: EgrClient) -> None:
        out = client.search(query="vector similarity", k=5, detail="paths")
        assert out["results"]
        for hit in out["results"]:
            assert "match" not in hit
            assert "body" not in hit
            assert "truncated" not in hit
            assert "line_end" in hit

    def test_search_full_includes_body_with_truncation_flag(
        self, client: EgrClient
    ) -> None:
        out = client.search(query="rust main function", k=3, detail="full")
        assert out["results"]
        for item in out["results"]:
            assert isinstance(item["body"], str)
            assert item["truncated"] in (True, False)
            assert len(item["body"]) <= BODY_CHAR_LIMIT
            # egr emits `match` OR `body` per hit; with detail=full every
            # hit must carry a body, and any match present (snippet-level
            # key) is also allowed through shaping.
            assert "rrf" not in item and "score" not in item

    def test_search_per_file_caps_and_backfills(self, client: EgrClient) -> None:
        """manychunks.md holds many chunks in one file; per_file=1 must cap
        that file's hits (suppressed_same_file > 0) while keeping the
        result count filled via backfill. Other corpus files may or may not
        rank here; what matters is the cap's accounting.
        """
        out = client.search(query="alpha omega block", k=8, per_file=1)
        assert out["results"]
        assert "files" in out
        assert "suppressed_same_file" in out
        assert out["suppressed_same_file"] > 0, (
            "per_file=1 on a one-file-dominant corpus must suppress hits"
        )
        assert out["files"] == len({hit["path"] for hit in out["results"]})

    def test_search_legs_and_cosine_present(self, client: EgrClient) -> None:
        out = client.search(query="embeddings semantic similarity", k=5)
        assert out["results"]
        for hit in out["results"]:
            legs = hit["legs"]
            assert set(legs.keys()) == {"vector", "lexical"}
            for value in legs.values():
                assert value is None or (
                    isinstance(value, int) and value >= 1
                )
            cosine = hit["cosine"]
            assert cosine is None or (
                isinstance(cosine, (int, float)) and 0.0 <= cosine <= 1.0
            )
            # rrf is gone even on live binary output.
            assert "rrf" not in hit

    def test_search_path_filter(self, client: EgrClient) -> None:
        out = client.search(query="vector similarity", path="vectors.txt", k=5)
        assert out["results"], "filtered search should still find vectors.txt"
        assert all(r["path"].endswith("vectors.txt") for r in out["results"])

    def test_search_no_results_returns_empty_list(self, client: EgrClient) -> None:
        """Current binaries emit real JSON with an empty ``results`` array for
        a ``--path`` filter that matches nothing (the literal ``no results``
        text is a <= 0.5.x quirk, kept only as compatibility in ``run_egr``).
        The shaper's legacy branch is covered separately by
        ``TestHelpers.test_shape_no_results_quirk``."""
        out = client.search(query="anything", path="no/such/subpath", k=5)
        assert out["results"] == []
        assert "note" not in out, (
            "current binary returns real JSON; the legacy 'no results' note "
            "must not be invented for it"
        )

    def test_search_rejects_bad_detail(self, client: EgrClient) -> None:
        with pytest.raises(EgrUsageError, match="detail"):
            client.search(query="x", detail="verbose")

    def test_status_shape(self, client: EgrClient) -> None:
        out = client.status()
        assert out["indexed"] is True
        assert out["paths"] == 5
        assert out["vectors"] == "consistent"
        assert out["binary_version"].startswith("egr ")

    def test_drop_single_then_status(self, client: EgrClient) -> None:
        out = client.drop(path=str(Path(client.root) / "bm25.md"))
        assert out == {"dropped": 1, "paths": 1}
        status = client.status()
        assert status["paths"] == 4

    def test_drop_all(self, client: EgrClient) -> None:
        out = client.drop(all=True)
        assert "scope" in out and out["scope"] == "all"
        # `dropped` counts chunks removed, not files (the padded corpus has
        # 19 chunks across its 5 files).
        assert out["dropped"] == 19

    def test_drop_requires_exactly_one_scope(self, client: EgrClient) -> None:
        with pytest.raises(EgrUsageError, match="exactly one"):
            client.drop()
        with pytest.raises(EgrUsageError, match="exactly one"):
            client.drop(path=str(Path(client.root) / "bm25.md"), all=True)


# ----------------------------------------------------------------------
# Error paths (these are the contract the brief cares most about)
# ----------------------------------------------------------------------


class TestErrorPaths:
    def test_search_without_index_mentions_index(self, tmp_path: Path) -> None:
        """No-index search must surface an actionable error telling the
        agent to run index."""
        client = EgrClient(root=tmp_path)
        with pytest.raises(EgrCommandError) as excinfo:
            client.search(query="anything at all")
        message = excinfo.value.message
        assert "index" in message.lower()
        assert "egr index" in message
        assert excinfo.value.returncode == 1

    def test_timeout_names_command_and_limit(self, client: EgrClient) -> None:
        """~0s timeout must produce EgrTimeoutError naming command+limit."""
        started = time.monotonic()
        with pytest.raises(EgrTimeoutError) as excinfo:
            client.index(path=str(Path(client.root).parent), timeout=0.000001)
        elapsed = time.monotonic() - started
        assert elapsed < 10, "timeout must fail fast, not run to completion"
        err = excinfo.value
        assert "index" in " ".join(err.command)
        assert "0.000001s" in err.message
        assert "no retry" in err.message

    def test_index_timeout_message_is_partial_state(
        self, client: EgrClient
    ) -> None:
        """The timeout text must NOT claim the index state is 'unchanged'
        (index is incremental: a killed run leaves committed work)."""
        with pytest.raises(EgrTimeoutError) as excinfo:
            client.index(path=str(Path(client.root).parent), timeout=0.000001)
        message = excinfo.value.message
        assert "unchanged" not in message, (
            "timeout error must not claim index state is unchanged"
        )
        assert "partial" in message
        assert "resumes" in message

    def test_non_json_stdout_raises_json_error(
        self, client: EgrClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Force non-JSON stdout on exit 0 with a fake egr script."""
        fake = Path(client.root) / "egrdir"
        fake.mkdir(exist_ok=True)
        script = fake / "egr"
        script.write_text('#!/bin/sh\necho "this is definitely not json"\nexit 0\n')
        script.chmod(0o755)
        monkeypatch.setenv("EGR_BIN", str(script))
        with pytest.raises(EgrJsonError) as excinfo:
            client.run_egr(args=["status"])
        assert "not valid JSON" in excinfo.value.message or "non-JSON" in excinfo.value.message
        assert "this is definitely not json" in excinfo.value.message
        monkeypatch.delenv("EGR_BIN")

    def test_stderr_tail_included_on_failure(self, tmp_path: Path) -> None:
        client = EgrClient(root=tmp_path)
        with pytest.raises(EgrCommandError) as excinfo:
            client.index(path=str(tmp_path / "does_not_exist"))
        assert "path not accessible" in excinfo.value.message

    def test_never_shell_true(self, client: EgrClient) -> None:
        """Injected shell metacharacters in a query must not execute."""
        out = client.search(query='"; touch /tmp/opencode/egr_pwned_file; "', k=1)
        assert not Path("/tmp/opencode/egr_pwned_file").exists()
        assert isinstance(out, dict)

    def test_k_clamp_sent_to_binary(self, client: EgrClient, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict = {}

        original = client.run_egr

        def spy(args, root=None, timeout=120.0):
            captured["args"] = args
            return original(args, root=root, timeout=timeout)

        monkeypatch.setattr(client, "run_egr", spy)
        client.search(query="rust", k=5000)
        assert captured["args"][captured["args"].index("--k") + 1] == "100"


# ----------------------------------------------------------------------
# Server wiring (uses only public 4.x APIs in tests)
# ----------------------------------------------------------------------


class TestServerCreation:
    @pytest.mark.requires_fastmcp
    def test_create_yields_callable(self) -> None:
        from egr_mcp.server import create

        app = create(client=EgrClient(root=Path("/tmp/opencode")))
        assert app is not None

    @pytest.mark.requires_fastmcp
    def test_quick_schema_exposes_per_file(self) -> None:
        """A parameter an agent cannot see does not exist: ``per_file`` must be
        in the derived schema with the CLI's default of 1, and the docstring
        (the tool's description) must say 0 means unlimited."""
        import asyncio

        from egr_mcp.server import create

        app = create(client=EgrClient(root=Path("/tmp/opencode")))

        async def go():
            return {t.name: t for t in await app.list_tools()}

        quick_tool = asyncio.run(go())["quick"]
        props = quick_tool.parameters["properties"]
        assert props["per_file"]["default"] == 1
        assert set(props.keys()) == {
            "query", "path", "k", "detail", "judge", "per_file"
        }
        description = str(quick_tool.description).lower()
        assert "per_file" in description
        assert "unlimited" in description, "0 must be documented as unlimited"

    @pytest.mark.requires_fastmcp
    def test_search_schema_detail_enum(self) -> None:
        """fastmcp 4.1.7 must render Literal[...] as a real JSON enum."""
        import asyncio

        from egr_mcp.server import create

        app = create(client=EgrClient(root=Path("/tmp/opencode")))

        async def go():
            tools = await app.list_tools()
            return {t.name: t for t in tools}

        tools = asyncio.run(go())
        search_tool = tools["search"]
        props = search_tool.parameters["properties"]
        assert props["detail"]["enum"] == ["paths", "snippet", "full"]
        assert props["detail"]["default"] == "snippet"
        assert set(props.keys()) == {
            "query", "root", "path", "k", "detail", "per_file"
        }

    def test_binary_version_live(self) -> None:
        version = EgrClient(root=Path("/tmp/opencode")).binary_version()
        assert version.startswith("egr ")


class TestStructuredErrors:
    """egr >= 0.4.0 emits {"error":{message,hint}} on stdout for --json
    failures. The client must prefer that over the stderr tail (which is
    often empty under --quiet) so the actionable hint reaches the agent."""

    def test_empty_query_surfaces_message_and_hint(self, tmp_path: Path) -> None:
        client = EgrClient(root=tmp_path)
        with pytest.raises(EgrCommandError) as excinfo:
            client.search(query="")
        err = excinfo.value
        assert err.egr_message is not None, "structured message not parsed"
        assert "empty query" in err.egr_message.lower()
        assert err.hint and "search terms" in err.hint.lower()
        # The rendered error (what an MCP client sees) carries both.
        assert "fix:" in err.message

    def test_unindexed_root_hint_tells_agent_to_index(self, tmp_path: Path) -> None:
        client = EgrClient(root=tmp_path)
        with pytest.raises(EgrCommandError) as excinfo:
            client.search(query="anything")
        err = excinfo.value
        assert err.hint is not None
        assert "egr index" in err.hint

    def test_structured_error_parses_nothing_from_plain_stderr(self) -> None:
        # Defensive: a non-JSON stdout must not be mistaken for an envelope.
        assert EgrClient._structured_error("Error: boom") is None
        assert EgrClient._structured_error("") is None
        assert EgrClient._structured_error('{"results": []}') is None
