"""Input ceremony, in one place (SPEC §5: ceremony lives in the backend).

Port of ``src/ceremony.rs`` at 0.9.1 plus the ``Kind::Static`` arm from
``fix/static-daemon``. The strings are the blake3 input of the §9.1 embedding
cache key, so a byte of drift silently re-keys vectors: this module is the
single definition and the parity test pins it against the Rust binary.

Two env knobs, read raw. Callers must export the RESOLVED values, exactly
as ``Config::apply()`` does before the Rust ceremony runs: the CLI spelling
``none`` becomes the backend's ``""``, so ``EGR_DOC_TITLE=none`` is a config
input, never a ceremony one.

* ``EGR_DOC_TITLE``  — ``""`` (raw), ``file``, ``parent``.
* ``EGR_QUERY_TASK`` — the instruction carried by the query template.

``pair`` deliberately keeps the Rust free function's EMPTY defaults, not
``file``/``code retrieval``: see its docstring.
"""

import os
import re
from enum import StrEnum

import blake3

# The chunker owns these two defaults (``pyegr.chunker``); repetition here is
# the same one the Rust ceremony has (it reads ``chunker::CHUNK_*``). A digest
# must answer what the chunker DID, not what argv said. ``test_ceremony_parity``
# asserts equality whenever ``pyegr.chunker`` is importable.
_DEFAULT_CHUNK_MAX_CHARS = 2000
_DEFAULT_CHUNK_OVERLAP_LINES = 0

_UINT_RE = re.compile(r"\+?[0-9]+")
_USIZE_MAX = (1 << 64) - 1


class CeremonyError(ValueError):
    """A kind with no template of the requested shape was asked for one."""


class Kind(StrEnum):
    """Which template to apply — one value per model family.

    ``Judge`` and ``Static`` are pair/raw-only: neither contributes text to an
    index, and ``document_digest`` refuses both.
    """

    Stub = "stub"
    Gemma = "gemma"
    F2llm = "f2llm"
    Judge = "judge"
    Static = "static"

    def as_str(self) -> str:
        """Stable name for messages and the digest."""
        return str(self.value)

    def is_embedder(self) -> bool:
        """True when this kind decorates text that is PERSISTED in an index."""
        return self in (Kind.Stub, Kind.Gemma, Kind.F2llm)

    @classmethod
    def from_model_id(cls, model_id: str) -> "Kind":
        """Resolve the kind from the backend's own ``model_id``.

        Reading ``EGR_EMBEDDER`` again would break on the ``auto`` backend:
        the digest would say ``Stub`` while the model decorated as f2llm, and
        a ``--doc-title`` change would be silently skipped.
        """
        if model_id.startswith("gemma-2-q8"):
            return cls.Gemma
        if model_id.startswith("f2llm-80m-q8"):
            return cls.F2llm
        if model_id.startswith("hs-rerank-1"):
            return cls.Judge
        if model_id.startswith("potion-code-16m"):
            return cls.Static
        # stub-{dim} and anything unrecognised: raw bodies.
        return cls.Stub


def _components(path: str) -> list[str]:
    """Rust ``Path::components``: ``.`` normalised away except a leading one."""
    if not path:
        return []
    comps: list[str] = []
    i = 0
    n = len(path)
    if path[0] == "/":
        comps.append("/")
        while i < n and path[i] == "/":
            i += 1
    while i < n:
        j = path.find("/", i)
        if j < 0:
            j = n
        seg = path[i:j]
        if seg == "":
            pass
        elif seg == ".":
            # CurDir survives only when the path literally starts with ".";
            # ``a/./b``, ``a/b/`` and ``a/b/.`` all normalise to ``a/b``.
            if i == 0:
                comps.append(".")
        elif seg == "..":
            comps.append("..")
        else:
            comps.append(seg)
        i = j + 1
    return comps


def _file_name(path: str) -> str | None:
    """Rust ``Path::file_name``: last Normal component, else ``None``."""
    comps = _components(path)
    if comps and comps[-1] not in ("/", "..", "."):
        return comps[-1]
    return None


def _parent_file_name(path: str) -> str | None:
    """``file_name(parent(path))`` with Rust's component rules."""
    comps = _components(path)
    # parent() is None when the path is empty or ends in a root/prefix.
    if not comps or comps[-1] == "/":
        return None
    parent = comps[:-1]
    if parent and parent[-1] not in ("/", "..", "."):
        return parent[-1]
    return None


def _document_title(path: str, doc_title: str) -> str:
    """``title:`` component: basename, or ``dir/file`` in ``parent`` mode."""
    name = _file_name(path)
    if doc_title == "parent":
        parent = _parent_file_name(path)
        if parent is not None and name is not None:
            return f"{parent}/{name}"
    return name if name is not None else path


def document(kind: Kind, doc_title: str, path: str, body: str) -> str:
    """The exact string handed to the model for one indexed chunk."""
    match kind:
        case Kind.Stub | Kind.Static:
            # Raw: the stub is a control arm; a static table was trained on
            # bare text, so any prefix is content it never saw.
            return body
        case Kind.Gemma:
            # Always prefixes — the card has no raw document mode.
            return f"title: {_document_title(path, doc_title)} | text: {body}"
        case Kind.F2llm:
            # Card default is raw; `file` measured 22/26 against raw's 18/26
            # vector recall on the probe corpus (SPEC §5.3), hence the shipped
            # default.
            if doc_title == "":
                return body
            return f"title: {_document_title(path, doc_title)} | text: {body}"
        case Kind.Judge:
            raise CeremonyError(
                "ceremony.document called for Kind.Judge — a cross-encoder has "
                "no document template; a judge must never reach the index path"
            )


def query(kind: Kind, query_task: str, text: str) -> str:
    """The exact string handed to the model for one query."""
    match kind:
        case Kind.Stub | Kind.Static:
            return text
        case Kind.Gemma:
            return f"task: {query_task} | query: {text}"
        case Kind.F2llm:
            # Newline and the space after `Query:` are part of the card.
            return f"Instruct: {query_task}\nQuery: {text}"
        case Kind.Judge:
            raise CeremonyError(
                "ceremony.query called for Kind.Judge — a cross-encoder takes "
                "a PAIR; use ceremony.pair with the raw query text"
            )


def pair(kind: Kind, q: str, path: str, body: str) -> tuple[str, str]:
    """The JUDGE ceremony: the two raw pieces of a cross-encoder pair.

    The tokenizer's own template inserts the separators, so a ``query:`` /
    ``document:`` prefix would be scored as content. An EMBEDDER used as a
    judge scores the same decorated strings the index stores, which is what
    ``--judge f2llm`` means.

    Env defaults here are EMPTY, matching the Rust free function exactly.
    ``Ceremony::from_env`` defaults are ``file`` / ``code retrieval``; when the
    env is unset the two disagree for the embedder kinds. That asymmetry is
    ported, not repaired: the shipped ``CosineJudge`` path calls
    ``query_input``/``chunk_input`` (which use ``from_env``), so the binary has
    no observable free-function oracle for the unset case.
    """
    match kind:
        case Kind.Stub | Kind.Judge | Kind.Static:
            return q, body
        case Kind.Gemma | Kind.F2llm:
            return (
                query(kind, os.environ.get("EGR_QUERY_TASK", ""), q),
                document(kind, os.environ.get("EGR_DOC_TITLE", ""), path, body),
            )


def _env_usize(key: str, lo: int, hi: int, default: int) -> int:
    """``str::parse::<usize>`` then a range filter, else ``default``.

    Rust rejects whitespace, underscores, signs other than ``+`` and
    non-ASCII digits; ``int()`` accepts most of those, so the grammar is
    checked explicitly.
    """
    raw = os.environ.get(key)
    if raw is None or _UINT_RE.fullmatch(raw) is None:
        return default
    try:
        n = int(raw)
    except ValueError:
        return default
    if n > _USIZE_MAX:
        return default
    return n if lo <= n <= hi else default


def document_digest(kind: Kind) -> str:
    """blake3 over every index-side input that shapes embedded chunk text.

    Inputs: kind, doc-title mode, whole-chunk char cap, line overlap. A new
    knob that moves text or boundaries MUST be added to the key string and the
    version prefix bumped, or a warm index keeps stale chunks (the 0.8.0 bug:
    ``index --chunk-max-chars`` on a warm root re-used the old chunking).

    Deliberately NOT inputs: ``query_task`` (query-side only), ``model_id``
    (gated separately by ``meta``), ``quick``'s candidate/rerank knobs
    (transient; ``quick`` persists nothing), and any judge or static filter
    (neither persists text).
    """
    if not kind.is_embedder():
        raise CeremonyError(
            f"ceremony.document_digest asked for a non-index kind ({kind!r}): "
            "neither a cross-encoder nor a static filter persists text, so "
            "neither may key an index digest"
        )
    doc_title = os.environ.get("EGR_DOC_TITLE", "file")
    cap = _env_usize(
        "EGR_CHUNK_MAX_CHARS", 500, 20_000, _DEFAULT_CHUNK_MAX_CHARS
    )
    overlap = _env_usize(
        "EGR_CHUNK_OVERLAP_LINES", 0, 20, _DEFAULT_CHUNK_OVERLAP_LINES
    )
    key = (
        "egr-doc-ceremony-v1"
        f"|kind={kind.as_str()}"
        f"|doc_title={doc_title}"
        f"|chunk_max_chars={cap}"
        f"|chunk_overlap_lines={overlap}"
    )
    return blake3.blake3(key.encode()).hexdigest()
