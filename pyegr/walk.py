"""Tree walk, per-file filter, census and dry-run counting.

Ported from `src/commands/fs.rs` (`collect_files`), `src/commands/index.rs`
(`indexable`) and `src/commands/index_dry.rs`. This is the front half of
`index` and pass 1 of `quick`; the per-file chunk counts come from the ported
`pyegr.chunker` (single-implementation rule: never a second chunker).

Ignore semantics are the `ignore` crate's (0.4.34, ripgrep's walker), and they
are not git's. Reproduced, each verified against the 0.9.1 binary:

* `.ignore` at any level of the chain, always;
* `.gitignore` only inside a repo: the crate's `require_git` defaults to TRUE,
  so in a scratch tree with no `.git/` a `.gitignore` is inert (measured);
  once a `.git` marker is crossed, `.gitignore` files ABOVE that marker are
  not consulted either (`saw_git` in the crate);
* `.git/info/exclude`, and the global exclude, only when a repo is present;
* hidden files are CONTENT (`standard_filters(true)` then `.hidden(false)`);
* `.rgignore` is NOT read — `custom_ignore_filenames` is unset, so the claim in
  `fs.rs`'s doc comment is wrong for 0.4.34 (measured: a `.rgignore` tree
  indexes the file it names);
* precedence, per entry: `.ignore` > `.gitignore` > `info/exclude` > global;
  within one file the LAST matching pattern wins; deeper directories beat
  shallower ones;
* an explicitly named file or directory target is never filtered by ignore
  rules (`egr index .env` must not silently do nothing);
* `.git` (any component), `<root>/egr`, `<root>/egr.force-parked` and the
  walk root's own `target/` are excluded by exact path, never by name.

`pathspec` does the pattern matching. The traversal, file precedence and the
repo-marker boundary are ours because no library implements the `ignore`
crate's particular rules (see the notes above).
"""

import dataclasses
import os
from pathlib import Path
from typing import Callable

import pathspec

from pyegr.budget import (
    DEFAULT_BUDGET_SECONDS,
    DEFAULT_MAX_BYTES,
    DEFAULT_UNION_CAP,
    BudgetExceeded,
    MaxBytesExceeded,
    NoTextToSearch,
    budget_message,
    empty_message,
    max_bytes_message,
    projected_seconds,
)
from pyegr.chunker import chunk, chunk_max_chars

#: `fs.rs::MAX_FILE_BYTES`. Strict `>`, so a file of exactly 32 MiB is indexed.
MAX_FILE_BYTES = 32 * 1024 * 1024

#: `indexable`'s NUL sniff window. A NUL in the first 8 KB means binary.
BINARY_SNIFF_BYTES = 8192

#: Ignore-file kinds, in the order `Ignore::matched` resolves them.
_KIND_IGNORE = 0
_KIND_GITIGNORE = 1
_KIND_EXCLUDE = 2
_KIND_GLOBAL = 3


class WalkError(Exception):
    """The walk cannot proceed at all: a missing/unreadable target, or a file
    that cannot be opened when reading its text. Rust treats these as fatal
    (`with_context(..)?`), unlike the counted skips."""


@dataclasses.dataclass(slots=True)
class FileStats:
    """The walk/filter counters. Mutable: it is an accumulator, not a row.

    `seen` is the walk's count of files that passed the filters; every skip is
    counted separately and named, because an uncounted skip is the silent
    failure SPEC §2.5 forbids. `warnings` holds lines the CLI renders to
    stderr (no printing from library code).
    """

    seen: int = 0
    unchanged: int = 0
    updated: int = 0
    binary: int = 0
    too_big: int = 0
    non_utf8: int = 0
    failed: int = 0
    pruned: int = 0
    warnings: list[str] = dataclasses.field(default_factory=list)

    def skip_summary(self) -> str:
        """`index`'s human line: counts in the Rust order, "no skips" if none."""
        parts = [
            f"{n} {label}"
            for n, label in (
                (self.unchanged, "unchanged"),
                (self.binary, "binary"),
                (self.too_big, ">32MB"),
                (self.non_utf8, "non-utf8"),
                (self.failed, "failed"),
                (self.pruned, "pruned"),
            )
            if n > 0
        ]
        return ", ".join(parts) if parts else "no skips"

    def skip_warnings(self) -> list[str]:
        """`warn_on_skips`: one line per non-zero skip category, not `pruned`."""
        return [
            f"warning: {n} files skipped ({label})"
            for n, label in (
                (self.binary, "binary"),
                (self.too_big, ">32MB"),
                (self.non_utf8, "non-utf8"),
                (self.failed, "failed"),
            )
            if n > 0
        ]


@dataclasses.dataclass(frozen=True, slots=True)
class Census:
    """Pass-1 result: what a `quick` run would retain, nothing retained yet.

    `stats` is the projection artifact and is deliberately NOT the user-facing
    skip object: pass 2 re-walks and re-counts the same files, so seeding pass
    2 from these counters double-counted every skip (measured `binary:2` for
    one NUL file on the Rust side).
    """

    files: int
    text_bytes: int
    est_chunks: float
    stats: FileStats


@dataclasses.dataclass(frozen=True, slots=True)
class DryRun:
    """What `index --dry-run` reports. Every field is measured except
    `est_seconds`, which is the shared throughput projection."""

    root: str
    target: str
    files_seen: int
    files_would_update: int
    files_unchanged: int
    chunks: int
    bytes: int
    est_seconds: float
    skipped: dict[str, int]
    #: Cached embedding rows a real run would serve without inference. Owned by
    #: the store lane (`Store.cached_vectors`); 0 when no index exists.
    cached_vectors: int = 0

    def as_json_obj(self) -> dict[str, object]:
        """The oracle's key set, in its order, with `dry_run`/`wrote`."""
        return {
            "dry_run": True,
            "wrote": False,
            "root": self.root,
            "target": self.target,
            "files_seen": self.files_seen,
            "files_would_update": self.files_would_update,
            "files_unchanged": self.files_unchanged,
            "chunks": self.chunks,
            "bytes": self.bytes,
            "cached_vectors": self.cached_vectors,
            "est_seconds": round(self.est_seconds, 2),
            "skipped": dict(self.skipped),
        }


def canonical(path: Path) -> Path:
    """`fs.rs::canonical`: resolve, and name the path in the failure because
    "No such file" with no path is the error shape that wastes a support round."""
    try:
        return path.resolve(strict=True)
    except OSError as e:
        raise WalkError(
            f"path not accessible: {path}: {e.strerror} (os error {e.errno})"
        ) from e


def is_noise_dir(path: Path) -> bool:
    """Any component named `.git`. `target` is NOT excluded by name (T2): only
    the walk root's own `target/` is, by exact prefix in `_excluded`."""
    return ".git" in path.parts


def force_park_path(root: Path) -> Path:
    """Where `--force` parks the index it is about to replace (D1). A park
    orphaned by a crash must not be walked as content."""
    return root / "egr.force-parked"


def under_index_dir(root: Path, path: Path) -> bool:
    """Exact-prefix exclusion of `<root>/egr` and the parked sibling. Never a
    user directory that merely happens to be named `egr`."""
    return path.is_relative_to(root / "egr") or path.is_relative_to(force_park_path(root))


# --------------------------------------------------------------------------
# ignore files
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class _IgnoreFile:
    kind: int
    base: Path
    patterns: tuple[pathspec.Pattern, ...]
    dir_only: tuple[bool, ...]

    def decide(self, path: Path, is_dir: bool) -> bool | None:
        """True = ignored, False = whitelisted, None = no rule matched.

        The crate's `matched_stripped` walks the rules in REVERSE (last match
        wins) and SKIPS a directory-only rule for a non-directory. That guard
        is load-bearing, not cosmetic: `node_modules/` must not decide for
        `node_modules/x.js`. In a normal walk the directory was pruned before
        its contents could be tested, so the two agree; when the ignored
        directory is the explicit target root (never matched against ignore
        rules) the crate walks its contents, and only this guard reproduces
        that (`egr index node_modules` indexes it).

        The trailing-slash retry exists because a dir-only rule's path form
        only matches the directory itself (`build/` does not match `build`);
        a content glob (`doc/**`) must NOT be retried, or it would prune the
        directory and lose a `!doc/keep.txt` whitelist.
        """
        rel = path.relative_to(self.base).as_posix()
        for pattern, dir_only in zip(reversed(self.patterns), reversed(self.dir_only)):
            if dir_only and not is_dir:
                continue
            if pattern.match_file(rel) is not None:
                return bool(pattern.include)
            if is_dir and dir_only and pattern.match_file(rel + "/") is not None:
                return bool(pattern.include)
        return None


@dataclasses.dataclass(frozen=True, slots=True)
class _Layer:
    """One directory's ignore files, plus the repo marker that lives there."""

    directory: Path
    has_git: bool
    ignores: tuple[_IgnoreFile, ...]


def _read_ignore_file(path: Path) -> _IgnoreFile | None:
    """Parse one ignore file. Undecodable bytes are replaced, matching the
    crate's `from_utf8_lossy`; an unreadable file is absent, not fatal."""
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    text = raw.decode("utf-8", "replace")
    lines = text.splitlines()
    if not lines:
        return None
    spec = pathspec.GitIgnoreSpec.from_lines(lines)
    if not spec.patterns:
        return None
    dir_only = tuple(str(p.pattern).rstrip().endswith("/") for p in spec.patterns)
    return _IgnoreFile(
        kind=_KIND_IGNORE,
        base=path.parent,
        patterns=tuple(spec.patterns),
        dir_only=dir_only,
    )


def _load_ignores(directory: Path) -> tuple[_IgnoreFile, ...]:
    """The ignore files a directory contributes, in crate precedence order."""
    found: list[_IgnoreFile] = []
    for attr, kind in ((".ignore", _KIND_IGNORE), (".gitignore", _KIND_GITIGNORE)):
        loaded = _read_ignore_file(directory / attr)
        if loaded is not None:
            found.append(
                _IgnoreFile(kind, loaded.base, loaded.patterns, loaded.dir_only)
            )
    git_dir = directory / ".git"
    if git_dir.is_dir():
        exclude = _read_ignore_file(git_dir / "info" / "exclude")
        if exclude is not None:
            found.append(
                _IgnoreFile(_KIND_EXCLUDE, directory, exclude.patterns, exclude.dir_only)
            )
    return tuple(found)


def _layer(directory: Path, no_ignore: bool) -> _Layer:
    has_git = (directory / ".git").exists() or (directory / ".jj").exists()
    ignores = () if no_ignore else _load_ignores(directory)
    return _Layer(directory, has_git, ignores)


def _global_ignore(base_dir: Path) -> _IgnoreFile | None:
    """git's default global exclude (`core.excludesFile` is not followed).

    Only applied inside a repo, like the crate. This box has no such file, and
    a wrong global rule could hide content, so the default path is used alone
    and the limitation is named rather than guessed at.
    """
    xdg = os.environ.get("XDG_CONFIG_HOME")
    candidate = (Path(xdg) if xdg else Path.home() / ".config") / "git" / "ignore"
    loaded = _read_ignore_file(candidate)
    if loaded is None:
        return None
    return _IgnoreFile(_KIND_GLOBAL, base_dir, loaded.patterns, loaded.dir_only)


def _decide(
    chain: list[_Layer],
    git_index: int | None,
    global_ignore: _IgnoreFile | None,
    path: Path,
    is_dir: bool,
) -> bool | None:
    """Resolve the ignore decision for one entry.

    Per kind, the DEEPEST file with a matching rule wins; kinds then resolve
    `.ignore` > `.gitignore` > exclude > global. Gitignore/exclude/global are
    only consulted at or below the deepest `.git` marker (`git_index`), which
    is the crate's `any_git` + `saw_git` pair. The global file has no depth
    (one matcher for the whole walk), so it is resolved outside the chain.
    """
    by_kind: dict[int, bool] = {}
    for index in range(len(chain) - 1, -1, -1):
        layer = chain[index]
        if not layer.ignores:
            continue
        for ig in layer.ignores:
            if ig.kind in by_kind:
                continue
            if ig.kind != _KIND_IGNORE and (git_index is None or index < git_index):
                continue
            decision = ig.decide(path, is_dir)
            if decision is not None:
                by_kind[ig.kind] = decision
    if global_ignore is not None and git_index is not None:
        decision = global_ignore.decide(path, is_dir)
        if decision is not None:
            by_kind[_KIND_GLOBAL] = decision
    for kind in (_KIND_IGNORE, _KIND_GITIGNORE, _KIND_EXCLUDE, _KIND_GLOBAL):
        if kind in by_kind:
            return by_kind[kind]
    return None


# --------------------------------------------------------------------------
# the walk
# --------------------------------------------------------------------------


def _excluded(root: Path, target: Path, path: Path) -> bool:
    """The crate's `filter_entry`: index artifacts, `.git`, root `target/`."""
    return (
        under_index_dir(root, path)
        or is_noise_dir(path)
        or path.is_relative_to(target / "target")
    )


class _Walk:
    """Shared state for the recursive descent: paths, counters, error lines."""

    def __init__(
        self, root: Path, target: Path, stats: FileStats, no_ignore: bool
    ) -> None:
        self.root = root
        self.target = target
        self.stats = stats
        self.no_ignore = no_ignore
        self.files: list[Path] = []
        self.errors = 0
        self.global_ignore = None if no_ignore else _global_ignore(self.target)

    def run(self) -> list[Path]:
        ancestors = [
            _layer(d, self.no_ignore) for d in reversed(self.target.parents)
        ]
        chain = ancestors + [_layer(self.target, self.no_ignore)]
        git_index = None
        if not self.no_ignore:
            git_index = next(
                (i for i in range(len(chain) - 1, -1, -1) if chain[i].has_git),
                None,
            )
        self._descend(self.target, chain, git_index)
        if self.errors > 0:
            self.stats.warnings.append(
                f"warning: {self.errors} directory-entries unreadable (permissions?)"
            )
        return self.files

    def _note_error(self, err: OSError) -> None:
        if not self.files and self.errors == 0:
            self.stats.warnings.append(
                f"warning: nothing under {self.target} passed the ignore filter "
                f"({err}); pass --no-ignore to index it anyway"
            )
        self.errors += 1

    def _descend(self, directory: Path, chain: list[_Layer], git_index: int | None) -> None:
        try:
            entries = os.scandir(directory)
        except OSError as e:
            self._note_error(e)
            return
        with entries:
            try:
                for entry in entries:
                    self._visit(Path(entry.path), entry, chain, git_index)
            except OSError as e:
                self._note_error(e)

    def _visit(
        self,
        path: Path,
        entry: os.DirEntry[str],
        chain: list[_Layer],
        git_index: int | None,
    ) -> None:
        if _excluded(self.root, self.target, path):
            return
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
            is_file = entry.is_file(follow_symlinks=False)
        except OSError as e:
            self._note_error(e)
            return
        if not is_dir and not is_file:
            # Symlink (follow_links(false)), socket, fifo: not content here.
            return
        if _decide(chain, git_index, self.global_ignore, path, is_dir) is True:
            return
        if is_dir:
            layer = _layer(path, self.no_ignore)
            chain.append(layer)
            child_git = len(chain) - 1 if layer.has_git else git_index
            self._descend(path, chain, child_git)
            chain.pop()
        else:
            self.stats.seen += 1
            self.files.append(path)


def collect_files(
    root: Path,
    target: Path,
    stats: FileStats,
    no_ignore: bool = False,
) -> list[Path]:
    """Files under `target`, or the single file itself.

    An explicit file target wins unconditionally (counted in `seen`, pushed
    as-is); an explicit directory target is walked even when a parent rule
    ignores it. Targets are expected canonical (call `canonical` first).
    """
    if target.is_file():
        stats.seen += 1
        return [target]
    walk = _Walk(root, target, stats, no_ignore)
    return walk.run()


# --------------------------------------------------------------------------
# per-file filter
# --------------------------------------------------------------------------


def indexable(path: Path, stats: FileStats) -> tuple[str, os.stat_result] | None:
    """The file's text and metadata, or `None` after counting WHY not.

    Shared with the dry run on purpose: two copies of a four-branch filter is a
    promise to drift, and the dry run would then promise chunks the real run
    skips. Opens are fatal (Rust `with_context(..)?`) — a permission error on a
    file the walk named is not a quiet skip.
    """
    try:
        meta = path.stat()
    except OSError:
        stats.failed += 1
        return None
    if meta.st_size > MAX_FILE_BYTES:
        stats.too_big += 1
        return None
    try:
        with path.open("rb") as fh:
            head = fh.read(BINARY_SNIFF_BYTES)
    except OSError as e:
        raise WalkError(f"{path}: {e.strerror} (os error {e.errno})") from e
    if b"\x00" in head:
        stats.binary += 1
        return None
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        # Rust counts ANY read_to_string error (I/O included) as non_utf8.
        stats.non_utf8 += 1
        return None
    return text, meta


# --------------------------------------------------------------------------
# census (pass 1 of `quick`) and the dry-run report (front half of `index`)
# --------------------------------------------------------------------------


def census(
    target: Path,
    *,
    no_ignore: bool = False,
    budget_remaining: float = DEFAULT_BUDGET_SECONDS,
    max_bytes: int = DEFAULT_MAX_BYTES,
    rerank: bool = True,
    union_cap: int = DEFAULT_UNION_CAP,
) -> Census:
    """Pass 1: walk and classify, retain nothing, refuse the moment a guard
    trips.

    Both guards fire DURING the walk. Checking after it would enumerate a /usr
    tree (or 15 GB) before refusing; per file makes the refusal O(position of
    the file that crosses the line). Measured on a 6 MB synthetic tree at
    `--budget 3`: oracle refused at 1 MB in 0.03 s, this port in 0.10 s (the
    delta is interpreter start). The gate fires when enough TEXT is found, not
    at the first entry: a real /usr walk measured 14.69 s before crossing the
    line, so the "fails immediately" shape is the small-tree shape.

    The projection divides by the EFFECTIVE chunk cap. Projecting with the
    `CHUNK_MAX_CHARS` constant under-reported chunks by the ratio of the caps
    (4x at a 500-char cap), so the gate under-fired and `est_seconds` lied by
    the same factor. `chunk_max_chars()` is the same call pass 2's chunker
    makes, so the two cannot drift.
    """
    stats = FileStats()
    cap = float(chunk_max_chars())
    files = collect_files(target, target, stats, no_ignore)
    text_bytes = 0
    text_files = 0
    est_chunks = 0.0
    for path in files:
        try:
            meta = path.stat()
        except OSError:
            stats.failed += 1
            continue
        if meta.st_size > MAX_FILE_BYTES:
            stats.too_big += 1
            continue
        try:
            with path.open("rb") as fh:
                head = fh.read(BINARY_SNIFF_BYTES)
        except OSError:
            # Unreadable is not fatal in pass 1: a foreign tree's permission
            # error must not stop the census naming the tree's real size.
            stats.failed += 1
            continue
        if b"\x00" in head:
            stats.binary += 1
            continue
        text_bytes += meta.st_size
        text_files += 1
        est_chunks = text_bytes / cap
        if text_bytes > max_bytes:
            raise MaxBytesExceeded(max_bytes_message(text_bytes, max_bytes))
        if projected_seconds(est_chunks, rerank, union_cap) > budget_remaining:
            raise BudgetExceeded(
                budget_message(budget_remaining, est_chunks, text_bytes)
            )
    return Census(files=text_files, text_bytes=text_bytes, est_chunks=est_chunks, stats=stats)


def refuse_empty(result: Census) -> None:
    """`quick::run`'s all-binary refusal. Names every counter: "no text to
    search" with no numbers was indistinguishable from a broken path."""
    if result.files == 0:
        stats = result.stats
        raise NoTextToSearch(
            empty_message(
                files=stats.seen,
                binary=stats.binary,
                too_big=stats.too_big,
                non_utf8=stats.non_utf8,
                failed=stats.failed,
            )
        )


def dry_run(
    root: Path,
    target: Path,
    *,
    no_ignore: bool = False,
    unchanged: Callable[[Path, str, os.stat_result], bool] | None = None,
) -> DryRun:
    """Predict an `index` run: same walk, same filter, same chunker, no writes.

    `unchanged` is the store's skip predicate (path, text, metadata) -> bool.
    It defaults to `None`, i.e. "nothing is in an index yet", which is the
    truth for a tree with no `<root>/egr/` and is why a dry run can be honest
    without opening a store. The store port plugs its `file_unchanged` in here.
    """
    stats = FileStats()
    files = collect_files(root, target, stats, no_ignore)
    chunk_total = 0
    byte_total = 0
    for path in files:
        loaded = indexable(path, stats)
        if loaded is None:
            continue
        text, meta = loaded
        if unchanged is not None and unchanged(path, text, meta):
            stats.unchanged += 1
            continue
        stats.updated += 1
        for c in chunk(text):
            chunk_total += 1
            # Rust `String::len` is BYTES; len(str) would under-count UTF-8.
            byte_total += len(c.text.encode("utf-8"))
    return DryRun(
        root=str(root),
        target=str(target),
        files_seen=stats.seen,
        files_would_update=stats.updated,
        files_unchanged=stats.unchanged,
        chunks=chunk_total,
        bytes=byte_total,
        est_seconds=projected_seconds(float(chunk_total), False, 0),
        skipped={
            "binary": stats.binary,
            "too_big": stats.too_big,
            "non_utf8": stats.non_utf8,
            "failed": stats.failed,
        },
    )
