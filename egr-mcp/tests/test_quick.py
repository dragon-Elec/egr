"""Tests for the index-free ``quick`` tool: shaping, arguments, live round trip.

The shaping tests need no binary; the live tests run the real one over
``probe/corpus``-style content written to a temp dir, so they prove the
no-preparation claim (nothing is created on disk) rather than assuming it.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Generator
from pathlib import Path

import pytest

from egr_mcp.client import (
    BODY_CHAR_LIMIT,
    EgrBinaryMissingError,
    EgrClient,
    EgrCommandError,
    EgrUsageError,
    resolve_binary,
    shape_quick_results,
)

try:
    BIN = str(resolve_binary())
except EgrBinaryMissingError:  # pragma: no cover - environment guard
    BIN = None

pytestmark = pytest.mark.skipif(
    BIN is None,
    reason="egr binary not found: set EGR_BIN or place egr on PATH",
)


@pytest.fixture(scope="session")
def tree() -> Generator[Path, None, None]:
    """A small, never-indexed tree with distinct topical content."""
    root = Path(
        subprocess.run(
            ["mktemp", "-d", "/tmp/opencode/egrquick.XXXXXX"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    files = {
        "auth_server.rs": (
            "// OAuth device flow: the client proves ownership of an account,\n"
            "// then redeems a short-lived grant for long-lived credentials.\n"
            "pub async fn exchange_grant(grant: &str) -> Result<Credentials> {\n"
            "    let resp = http.post(TOKEN_ENDPOINT)\n"
            "        .form(&[(\"grant_type\", \"authorization_code\")])\n"
            "        .send().await?;\n"
            "    Ok(Credentials { access: body.access_token })\n"
            "}\n"
        ),
        "vector_store.py": (
            "def cosine_similarity(a, b):\n"
            "    \"\"\"Compare two dense embedding vectors.\"\"\"\n"
            "    return dot(a, b) / (norm(a) * norm(b))\n"
        ),
        "rate_limit.md": (
            "# Rate limiting\n\n"
            "The token bucket refills at a fixed rate and rejects requests\n"
            "once the bucket is empty. This bounds burst traffic per client.\n"
        ),
    }
    for name, text in files.items():
        (root / name).write_text(text)
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="session")
def multichunk_tree() -> Generator[Path, None, None]:
    """A tree whose one file holds several separately-chunked blocks.

    The per-file cap is only observable when one path has more than one chunk:
    chunks are cut at ~2000 chars, so each block here is padded past that.
    """
    root = Path(
        subprocess.run(
            ["mktemp", "-d", "/tmp/opencode/egrquickmulti.XXXXXX"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    blocks = []
    for i in range(6):
        filler = " ".join(f"padding{i}word{j}" for j in range(120))
        blocks.append(
            f"Block {i}: alpha topic {i} discusses grant exchange variant {i}.\n{filler}\n"
        )
    (root / "manychunks.md").write_text("\n".join(blocks))
    (root / "other.md").write_text("A separate file about build profiles.\n")
    yield root
    shutil.rmtree(root, ignore_errors=True)


# ----------------------------------------------------------------------
# Shaping (pure, no binary)
# ----------------------------------------------------------------------


class TestQuickShaping:
    def test_drops_rrf_and_keeps_cosine_source(self) -> None:
        """``rrf`` must never reach the boundary; ``cosine_source`` must
        always, because ``quick``'s cosine is a rerank logit, not a cosine."""
        raw = {
            "query": "q",
            "k": 3,
            "mode": "static+rerank",
            "judge": "hs-rerank-1",
            "est_seconds": 1.81,
            "files": 2,
            "suppressed_same_file": 1,
            "skipped": {"binary": 1, "too_big": 0, "non_utf8": 0, "failed": 0},
            "results": [
                {
                    "rank": 1,
                    "path": "/a/auth.rs",
                    "line": 1,
                    "line_end": 17,
                    "legs": {"vector": 1, "lexical": None},
                    "cosine": -4.1438,
                    "cosine_source": "rerank",
                    "bm25": None,
                    "rrf": 0.016393,
                    "score": 0.9,
                    "match": {
                        "line": 1,
                        "text": "OAuth device flow",
                        "synthetic": False,
                        "locator": "occurrence",
                        "quote": "// OAuth device flow: the client proves ownership",
                        "quote_truncated": False,
                    },
                },
            ],
        }
        shaped = shape_quick_results(raw, 3, "snippet")
        hit = shaped["results"][0]
        assert "rrf" not in hit
        assert "score" not in hit
        assert hit["cosine"] == -4.1438
        assert hit["cosine_source"] == "rerank"
        assert shaped["mode"] == "static+rerank"
        assert shaped["judge"] == "hs-rerank-1"
        assert shaped["skipped"]["binary"] == 1
        # quick reads bytes now: freshness keys must not be synthesised.
        assert "stale" not in hit and "indexed_mtime" not in hit

    def test_citation_fields_survive(self) -> None:
        raw = {
            "query": "q",
            "k": 1,
            "results": [
                {
                    "rank": 1,
                    "path": "/a/x.rs",
                    "line": 3,
                    "line_end": 9,
                    "legs": {"vector": 2, "lexical": None},
                    "cosine": -1.5,
                    "cosine_source": "rerank",
                    "bm25": None,
                    "match": {
                        "line": 7,
                        "text": "…t",
                        "synthetic": False,
                        "locator": "term",
                        "quote": "let token = grant;",
                        "quote_truncated": False,
                    },
                }
            ],
        }
        hit = shape_quick_results(raw, 1, "snippet")["results"][0]
        assert hit["line"] == 3 and hit["line_end"] == 9
        assert hit["match"]["line"] == 7
        assert hit["match"]["quote"] == "let token = grant;"
        assert hit["match"]["locator"] == "term"

    def test_paths_detail_omits_match_and_body(self) -> None:
        raw = {
            "query": "q",
            "k": 1,
            "results": [
                {
                    "rank": 1, "path": "/a", "line": 1, "line_end": 2,
                    "legs": {"vector": 1, "lexical": None}, "cosine": -2.0,
                    "cosine_source": "rerank", "bm25": None,
                    "match": {"line": 1, "text": "t", "synthetic": False},
                    "body": "nope",
                }
            ],
        }
        hit = shape_quick_results(raw, 1, "paths")["results"][0]
        assert "match" not in hit and "body" not in hit

    def test_full_detail_caps_body(self) -> None:
        raw = {
            "query": "q",
            "k": 1,
            "results": [
                {
                    "rank": 1, "path": "/a", "line": 1, "line_end": 2,
                    "legs": {"vector": 1, "lexical": None}, "cosine": -2.0,
                    "cosine_source": "rerank", "bm25": None,
                    "body": "z" * 5000,
                }
            ],
        }
        hit = shape_quick_results(raw, 1, "full")["results"][0]
        assert hit["truncated"] is True
        assert len(hit["body"]) == BODY_CHAR_LIMIT

    def test_timings_pass_through_verbatim(self) -> None:
        """``timings_ms`` becomes ``timings`` unchanged: the wrapper may expose
        the binary's cost measurement, never compute, round or sum one. A
        caller must be able to see that most of a run was the judge."""
        raw = {
            "query": "q",
            "k": 1,
            "est_seconds": 1.5,
            "timings_ms": {
                "walk": 1,
                "static": 82,
                "rerank": 8704,
                "judge": 8704,
                "via_daemon": True,
                "judge_pairs": 2,
                "total": 8788,
            },
            "results": [],
        }
        shaped = shape_quick_results(raw, 1, "paths")
        assert shaped["timings"] == raw["timings_ms"]
        assert shaped["timings"]["judge"] == 8704
        assert shaped["timings"]["total"] == 8788
        assert "timings_ms" not in shaped, "the wire name must not leak through"

    def test_absent_timings_stay_absent(self) -> None:
        """No ``timings_ms`` on the wire means ``None``, never zeroes: an
        invented timing is a false claim about cost."""
        shaped = shape_quick_results({"query": "q", "k": 1, "results": []}, 1)
        assert shaped["timings"] is None


# ----------------------------------------------------------------------
# Arguments
# ----------------------------------------------------------------------


class TestQuickArguments:
    def test_rejects_empty_path(self, tree: Path) -> None:
        client = EgrClient(root=tree)
        with pytest.raises(EgrUsageError, match="path"):
            client.quick(query="anything", path="  ")

    def test_rejects_bad_judge(self, tree: Path) -> None:
        client = EgrClient(root=tree)
        with pytest.raises(EgrUsageError, match="judge"):
            client.quick(query="anything", path=str(tree), judge="magic")

    def test_rejects_bad_detail(self, tree: Path) -> None:
        client = EgrClient(root=tree)
        with pytest.raises(EgrUsageError, match="detail"):
            client.quick(query="anything", path=str(tree), detail="verbose")

    def test_does_not_pass_root_flag(self, tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """``quick`` never reads an index, so ``--root`` must not be sent."""
        client = EgrClient(root=tree)
        captured: dict = {}
        original = client.run_egr

        def spy(args, root=None, timeout=120.0, pass_root=True):
            captured["args"] = args
            captured["pass_root"] = pass_root
            return original(args, root=root, timeout=timeout, pass_root=pass_root)

        monkeypatch.setattr(client, "run_egr", spy)
        client.quick(query="token", path=str(tree), k=1)
        assert captured["pass_root"] is False
        assert "--root" not in captured["args"]

    def _args_for(self, client: EgrClient, **kwargs) -> list[str]:
        """Capture the argv a ``quick`` call would build, without running it."""
        captured: dict = {}
        original = client.run_egr

        def spy(args, **spy_kwargs):
            captured["args"] = args
            return original(args, **spy_kwargs)

        client.run_egr = spy  # type: ignore[method-assign]
        try:
            client.quick(query="token", path=str(client.root), k=1, **kwargs)
        finally:
            client.run_egr = original  # type: ignore[method-assign]
        return captured["args"]

    def test_per_file_default_is_omitted_from_argv(self, tree: Path) -> None:
        """At the CLI's own default (1) the flag is not sent, so a call stays
        byte-identical to the argv this wrapper built before the parameter."""
        args = self._args_for(EgrClient(root=tree))
        assert "--per-file" not in args

    def test_per_file_zero_disables_the_cap(self, tree: Path) -> None:
        """``0`` means unlimited and MUST reach the binary: it is the CLI's
        documented escape from the default cap of 1."""
        args = self._args_for(EgrClient(root=tree), per_file=0)
        assert args[args.index("--per-file") + 1] == "0"

    def test_per_file_is_clamped_and_defaults_to_quick_not_search(
        self, tree: Path
    ) -> None:
        """A junk value falls back to ``quick``'s 1, never ``search``'s 3."""
        args = self._args_for(EgrClient(root=tree), per_file=500)
        assert args[args.index("--per-file") + 1] == "100"
        assert "--per-file" not in self._args_for(
            EgrClient(root=tree), per_file="not-a-number"  # type: ignore[arg-type]
        )


# ----------------------------------------------------------------------
# Live, against the real binary
# ----------------------------------------------------------------------


class TestQuickLive:
    def test_needs_no_index_and_creates_no_state(self, tree: Path) -> None:
        """The whole point of ``quick``: a never-indexed tree, searched, with
        no ``egr/`` directory appearing afterwards."""
        client = EgrClient(root=tree)
        before = sorted(p.name for p in tree.iterdir())
        out = client.quick(query="oauth grant token", path=str(tree), k=3)
        assert out["results"], "quick must find the auth file"
        assert out["mode"], "mode must be reported"
        after = sorted(p.name for p in tree.iterdir())
        assert before == after, f"quick created state: {set(after) - set(before)}"
        assert not (tree / "egr").exists()

    def test_returns_citation_fields(self, tree: Path) -> None:
        client = EgrClient(root=tree)
        out = client.quick(query="cosine similarity vectors", path=str(tree), k=3)
        assert out["results"]
        hit = out["results"][0]
        assert hit["path"].endswith("vector_store.py")
        for key in ("rank", "line", "line_end", "legs", "cosine", "cosine_source"):
            assert key in hit, f"missing citation field {key}"
        assert "rrf" not in hit
        assert hit["cosine_source"] in ("rerank", "rerank_cosine")
        if "match" in hit:
            assert hit["match"]["locator"] in ("term", "occurrence", "preview")

    def test_judge_hs1_is_accepted(self, tree: Path) -> None:
        client = EgrClient(root=tree)
        out = client.quick(
            query="rate limit token bucket", path=str(tree), k=2, judge="hs1"
        )
        assert out["results"]
        assert "hs" in str(out["judge"])

    def test_judge_embedder_yields_bounded_cosine(self, tree: Path) -> None:
        """``--judge embedder`` produces ``cosine_source: rerank_cosine``,
        whose value IS a cosine and must be inside 0..1 — the documented
        difference from the hs1 logit path."""
        client = EgrClient(root=tree)
        out = client.quick(
            query="rate limit token bucket", path=str(tree), k=2, judge="embedder"
        )
        assert out["results"]
        for hit in out["results"]:
            assert hit["cosine_source"] == "rerank_cosine"
            assert 0.0 <= hit["cosine"] <= 1.0

    def test_paths_detail_is_compact(self, tree: Path) -> None:
        client = EgrClient(root=tree)
        out = client.quick(query="oauth", path=str(tree), k=2, detail="paths")
        for hit in out["results"]:
            assert "match" not in hit and "body" not in hit

    def test_full_detail_carries_body(self, tree: Path) -> None:
        client = EgrClient(root=tree)
        out = client.quick(query="oauth", path=str(tree), k=1, detail="full")
        hit = out["results"][0]
        assert isinstance(hit["body"], str)
        assert hit["truncated"] in (True, False)

    def test_bad_path_is_an_actionable_error(self, tree: Path) -> None:
        client = EgrClient(root=tree)
        with pytest.raises(EgrCommandError) as excinfo:
            client.quick(query="anything", path="/no/such/tree/anywhere", k=1)
        err = excinfo.value
        assert "path" in err.message.lower()
        assert err.hint, "the structured hint must survive"

    def test_per_file_two_keeps_two_rows_of_one_file(
        self, multichunk_tree: Path
    ) -> None:
        """The cap is observable in the result, not only in the argv: at the
        default (1) one file contributes one hit, at 2 it contributes two."""
        client = EgrClient(root=multichunk_tree)
        query = "alpha topic grant exchange"
        capped = client.quick(query=query, path=str(multichunk_tree), k=6, per_file=1)
        raised = client.quick(query=query, path=str(multichunk_tree), k=6, per_file=2)
        for out in (capped, raised):
            assert out["results"], "the multi-chunk tree must answer"
            per_path: dict[str, int] = {}
            for hit in out["results"]:
                per_path[hit["path"]] = per_path.get(hit["path"], 0) + 1
            assert max(per_path.values()) <= 2, per_path
        capped_per_path: dict[str, int] = {}
        raised_per_path: dict[str, int] = {}
        for hit in capped["results"]:
            capped_per_path[hit["path"]] = capped_per_path.get(hit["path"], 0) + 1
        for hit in raised["results"]:
            raised_per_path[hit["path"]] = raised_per_path.get(hit["path"], 0) + 1
        manychunks = next(p for p in raised_per_path if p.endswith("manychunks.md"))
        assert capped_per_path[manychunks] == 1
        assert raised_per_path[manychunks] == 2, raised_per_path
        assert capped["suppressed_same_file"] > raised["suppressed_same_file"]

    def test_live_result_carries_timings(self, tree: Path) -> None:
        """The new ``timings`` object comes off the real binary, so an agent
        can attribute the cost: ``total`` covers every stage the binary names."""
        client = EgrClient(root=tree)
        out = client.quick(query="oauth grant", path=str(tree), k=2)
        assert isinstance(out["timings"], dict), out.get("timings")
        assert out["timings"]["total"] >= 0
        assert "walk" in out["timings"]
