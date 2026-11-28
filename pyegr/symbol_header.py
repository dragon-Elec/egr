"""`EGR_HEADER`: the enclosing SCOPE CHAIN a code chunk sits inside.

A line-window chunk that begins mid-function carries no name. This module walks
the chunk's first byte up the tree-sitter tree and returns the declarations that
contain it, outermost first, exactly as `Nugine/astchunk`'s
`ContextualFormatter` prints them: one line per scope, 4 spaces of indent per
level, and the declaration text from the source (so parameters and return types
survive) rather than a bare name.

Why the chain and not a name: a chunk's static text already carries the path
line (`EGR_CONTEXT=path+title`), and E1.1 measured that the file identity alone
is worth +3 CoREB recall. The symbol is the next level of the same mechanism.

Refusals are counts, never guesses: no grammar for the extension, a parse with
ERROR nodes, a file with a line over the chunker's MAX_PIECE_CHARS (its piece
indices stop being line indices), or a chunk outside every scope. Each returns
an empty header with its reason, and `bench/stage1/header_census.py` reports the
tally per corpus.

The import path is lazy: `EGR_HEADER=off` (the default) must not import
tree-sitter at all, so the shipped `quick` pays nothing for this file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .chunker import MAX_PIECE_CHARS
from .errors import CommandError

#: `EGR_HEADER` — `off` (default) | `symbol` | `symbol+imports`.
HEADER_ENV = "EGR_HEADER"
HEADER_MODES = ("off", "symbol", "symbol+imports")

#: The legs that take the header. Static and FTS5 carry it; the judge keeps its
#: raw 110-word slice, because a header line would spend that slice's budget and
#: E1.1 measured the judge prefix costing top-1.
HEADER_LEGS = frozenset(("static", "fts"))

#: A declaration is one header line; cap it so a 40-parameter C++ signature
#: cannot spend the chunk's char budget on punctuation.
DISPLAY_MAX = 240
#: Names kept from the file's top-level imports, and the chars they may spend.
IMPORT_NAMES_MAX = 12
IMPORT_CHARS_MAX = 200

type Spec = tuple[str, tuple[str, ...], tuple[str, ...]]

#: Per-language tables. `scopes` are node types that name a region; `imports`
#: are file-level nodes worth listing. The grammar module is imported only when
#: a file of that language is actually parsed.
_SPECS: dict[str, Spec] = {
    # ext: (grammar module, scope node types, import node types)
    "py": ("tree_sitter_python", ("class_definition", "function_definition"),
           ("import_statement", "import_from_statement")),
    "rs": ("tree_sitter_rust",
           ("impl_item", "trait_item", "mod_item", "struct_item", "enum_item",
            "function_item"),
           ("use_declaration",)),
    "js": ("tree_sitter_javascript",
           ("class_declaration", "method_definition", "function_declaration",
            "generator_function_declaration", "arrow_function",
            "interface_declaration", "type_alias_declaration"),
           ("import_statement",)),
    "ts": ("tree_sitter_typescript",
           ("class_declaration", "method_definition", "function_declaration",
            "generator_function_declaration", "arrow_function",
            "interface_declaration", "type_alias_declaration"),
           ("import_statement",)),
    "tsx": ("tree_sitter_typescript",
            ("class_declaration", "method_definition", "function_declaration",
             "arrow_function", "interface_declaration", "type_alias_declaration"),
            ("import_statement",)),
    "go": ("tree_sitter_go",
           ("function_declaration", "method_declaration", "type_declaration"),
           ("import_declaration",)),
    "java": ("tree_sitter_java",
             ("class_declaration", "method_declaration",
              "constructor_declaration", "interface_declaration",
              "enum_declaration", "record_declaration"),
             ("import_declaration",)),
    "c": ("tree_sitter_c",
          ("function_definition", "struct_specifier", "enum_specifier"),
          ("preproc_include",)),
    "h": ("tree_sitter_cpp",
          ("function_definition", "class_specifier", "struct_specifier",
           "namespace_definition", "enum_specifier"),
          ("preproc_include",)),
    "cc": ("tree_sitter_cpp",
           ("function_definition", "class_specifier", "struct_specifier",
            "namespace_definition", "enum_specifier"),
           ("preproc_include",)),
    "cpp": ("tree_sitter_cpp",
            ("function_definition", "class_specifier", "struct_specifier",
             "namespace_definition", "enum_specifier"),
            ("preproc_include",)),
    "hpp": ("tree_sitter_cpp",
            ("function_definition", "class_specifier", "struct_specifier",
             "namespace_definition", "enum_specifier"),
            ("preproc_include",)),
    "rb": ("tree_sitter_ruby", ("module", "class", "method"), ()),
}

#: Nodes whose `name` lives on a parent declarator (`const f = () => {}`).
_DECLARATOR_SCOPES = ("arrow_function",)
#: Wrappers a chunk can start ON (`export class Foo`), which own the byte but
#: are not scopes; the chain descends into their first child at that byte.
_WRAPPERS = ("export_statement", "decorated_definition")
#: Parents that carry the `const`/`let` token, so the display line reads whole.
_DECLARATOR_PARENTS = ("lexical_declaration", "variable_declaration",
                       "export_statement")

#: Reasons a chunk got no header. `ok` is the only success.
REASONS = ("ok", "deduped", "no_scope", "no_grammar", "parse_failed",
           "long_line", "empty")


def header_mode() -> str:
    """Read `EGR_HEADER`; an unknown value is a usage error before the walk."""
    raw = os.environ.get(HEADER_ENV, "").strip()
    if not raw:
        return "off"
    if raw not in HEADER_MODES:
        raise CommandError(
            f"{HEADER_ENV} must be one of {', '.join(HEADER_MODES)}, got {raw!r}",
            hint="leave it unset for today's output, or set EGR_HEADER=symbol "
            "(or symbol+imports) to prepend the enclosing declarations to the "
            "static and FTS text of every code chunk that parses",
        )
    return raw


def spec_for(path: str) -> Spec | None:
    """`(grammar module, scope types, import types)` for `path`, by extension."""
    ext = path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
    return _SPECS.get(ext)


@dataclass(frozen=True, slots=True)
class Header:
    """The header lines for one chunk, plus why they are what they are."""

    lines: tuple[str, ...] = ()
    reason: str = "ok"

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


_EMPTY = Header((), "empty")


def _grammar(module: str, ext: str) -> Any | None:
    """The `tree_sitter.Language` for one file, or `None` when the wheel is absent."""
    import tree_sitter

    try:
        mod = __import__(module)
    except ImportError:
        return None
    if module == "tree_sitter_typescript":
        # This wheel ships two grammars and no plain `language()`.
        fn = getattr(mod, "language_tsx", None) if ext == "tsx" else None
        fn = fn or getattr(mod, "language_typescript", None)
        # ty picks the deprecated `int` overload because the wheels' capsule
        # return type is untyped; the runtime value IS a PyCapsule (checked).
        return None if fn is None else tree_sitter.Language(fn())  # ty: ignore[deprecated]
    fn = getattr(mod, "language", None)
    return None if fn is None else tree_sitter.Language(fn())  # ty: ignore[deprecated]


def _squash(raw: bytes) -> str:
    """One line of declaration text: whitespace runs collapsed, capped."""
    text = " ".join(raw.decode("utf-8", "replace").split())
    return text if len(text) <= DISPLAY_MAX else text[: DISPLAY_MAX - 1] + "…"


class FileScopes:
    """One file, parsed once, answering per-chunk scope queries.

    Construct with `open`; `None` means "no header is possible here" and the
    caller counts the reason (`no_grammar`, `long_line`, `parse_failed`).
    """

    __slots__ = ("_data", "_spec", "_root", "_lines", "_parser")

    def __init__(self, data: bytes, spec: Spec, root: Any, parser: Any) -> None:
        self._data = data
        self._spec = spec
        self._root = root
        self._parser = parser
        self._lines = _line_offsets(data)

    @classmethod
    def open(cls, text: str, path: str) -> tuple[FileScopes | None, str]:
        """Parse `text`; `(scopes, reason)` with reason `ok` on success."""
        spec = spec_for(path)
        if spec is None:
            return None, "no_grammar"
        ext = path.rsplit(".", 1)[-1].lower()
        if _has_long_line(text):
            # `split_long_lines` makes one physical line several pieces, so a
            # chunk's `start_line` stops being a line index. Never guess.
            return None, "long_line"
        try:
            lang = _grammar(spec[0], ext)
        except ImportError:
            lang = None
        if lang is None:
            return None, "no_grammar"
        import tree_sitter

        parser = tree_sitter.Parser(lang)
        data = text.encode("utf-8", "replace")
        tree = parser.parse(data)
        if tree.root_node.has_error:
            return None, "parse_failed"
        return cls(data, spec, tree.root_node, parser), "ok"

    def chain(self, start_line: int, body: str, *, imports: bool) -> Header:
        """The enclosing declarations of the chunk at `start_line` (1-based)."""
        off = self._offset(start_line)
        node = self._root.descendant_for_byte_range(off, off)
        frames: list[str] = []
        # A chunk can begin ON a wrapper (`export class Foo {` starts at the
        # `export` token, and the class_declaration opens 7 bytes later), so the
        # class is not an ANCESTOR of the offset and the walk finds nothing.
        # Only in that case, take the first scope that OPENS on the same line:
        # the chunk then starts at that declaration, and dedupe drops it.
        if node is not None and (
            node.type in _WRAPPERS
            or (node.parent is not None and node.parent.type in _WRAPPERS)
        ):
            wrapper = node if node.type in _WRAPPERS else node.parent
            assert wrapper is not None
            eol = self._data.find(b"\n", off)
            eol = len(self._data) if eol < 0 else eol
            node = _scope_between(wrapper, off, eol, self._spec[1])
        while node is not None:
            if node.type in self._spec[1]:
                display = self._display(node)
                if display:
                    frames.append(display)
            node = node.parent
        frames.reverse()
        if not frames:
            head = Header((), "no_scope") if not imports else Header(
                (*self._import_lines(body),), "no_scope")
            return head if head.lines else Header((), "no_scope")
        first = _squash_body_line(body)
        if first and _is_declaration(first, frames[-1]):
            frames.pop()
        lines = [("    " * i) + d for i, d in enumerate(frames)]
        if imports:
            lines.extend(self._import_lines(body))
        if not lines:
            return Header((), "deduped")
        return Header(tuple(lines), "ok")

    # -- internals ---------------------------------------------------------

    def _offset(self, start_line: int) -> int:
        i = start_line - 1
        if i < 0:
            return 0
        return self._lines[i] if i < len(self._lines) else len(self._data)

    def _display(self, node: Any) -> str:
        body = _body_node(node)
        if body is None:
            body = _brace_node(node)
        anchor = node
        if node.type in _DECLARATOR_SCOPES:
            anchor = node.parent or node
            while anchor.parent is not None and anchor.parent.type in _DECLARATOR_PARENTS:
                anchor = anchor.parent
        end = body.start_byte if body is not None else min(
            node.end_byte, node.start_byte + DISPLAY_MAX * 2)
        if end <= anchor.start_byte:
            return ""
        return _squash(self._data[anchor.start_byte:end])

    def _import_lines(self, body: str) -> tuple[str, ...]:
        first = _squash_body_line(body)
        if first and first.split(" ", 1)[0] in ("import", "from", "use", "using",
                                                "#include", "package", "require"):
            return ()  # the chunk IS the imports; repeating them adds nothing
        names: list[str] = []
        for child in self._root.named_children:
            if child.type not in self._spec[2]:
                continue
            names.extend(_import_names(child, self._data, self._spec[0]))
            if len(names) >= IMPORT_NAMES_MAX:
                break
        seen: list[str] = []
        for name in names:
            if name and name not in seen:
                seen.append(name)
        if not seen:
            return ()
        line = "imports: " + ", ".join(seen[:IMPORT_NAMES_MAX])
        if len(line) > IMPORT_CHARS_MAX:
            line = line[: IMPORT_CHARS_MAX - 1] + "…"
        return (line,)


def _scope_between(node: Any, lo: int, hi: int, types: tuple[str, ...]) -> Any | None:
    """The first scope node that OPENS between `lo` and `hi` (a line's span).

    Used when a chunk starts on a declaration wrapper: the walk up the tree
    cannot see a declaration that opens after the offset, but the chunk still
    begins at it.
    """
    if lo <= node.start_byte < hi and node.type in types:
        return node
    for child in node.children:
        if child.start_byte >= hi:
            break
        found = _scope_between(child, lo, hi, types)
        if found is not None:
            return found
    return None


def _body_node(node: Any, depth: int = 3) -> Any | None:
    """The declaration's body node: its own `body` field, else a child's.

    `type_declaration` -> `type_spec` -> `struct_type` is the Go case: the
    `type` keyword is on the grandparent and the braces are two levels down, so
    a display cut at the first nested `body` is what keeps `type Garden struct`
    whole. Two levels is enough for every grammar here and cannot reach a
    METHOD body inside a class, whose owner has its own `body` field already.
    """
    body = node.child_by_field_name("body")
    if body is not None or depth <= 0:
        return body
    for child in node.children:
        found = _body_node(child, depth - 1)
        if found is not None:
            return found
    return None


def _brace_node(node: Any, depth: int = 3) -> Any | None:
    """First descendant (bounded depth) whose text opens with `{`.

    Every C-family grammar names its body differently, and some (Go's
    `struct_type`) do not give it a FIELD at all: `type_declaration` >
    `type_spec` > `struct_type` > `field_declaration_list` is three levels, and
    cutting at the brace is what keeps `type Garden struct` whole instead of
    emitting the field list.
    """
    for child in node.children:
        if child.start_byte < child.end_byte and child.text[:1] == b"{":
            return child
    if depth <= 0:
        return None
    for child in node.children:
        found = _brace_node(child, depth - 1)
        if found is not None:
            return found
    return None


def _line_offsets(data: bytes) -> list[int]:
    offs = [0]
    for i, byte in enumerate(data):
        if byte == 10:  # b"\n"
            offs.append(i + 1)
    return offs


def _has_long_line(text: str) -> bool:
    return any(len(line) > MAX_PIECE_CHARS for line in text.split("\n"))


def _squash_body_line(body: str) -> str:
    for line in body.split("\n"):
        s = " ".join(line.split())
        if s:
            return s
    return ""


#: Leading declaration modifiers a chunk's first line may carry that the
#: display (cut at the BODY) does not, or the reverse: `export class Foo {` vs
#: `class Foo`, `pub async fn f()` vs `fn f()`. Stripped from both sides before
#: the dedupe comparison, never from the emitted text.
_MODIFIERS = frozenset(("export", "default", "public", "private", "protected",
                        "static", "internal", "pub", "async", "declare",
                        "abstract", "final", "sealed"))


def _strip_modifiers(line: str) -> str:
    words = line.split()
    i = 0
    while i < len(words) and words[i] in _MODIFIERS:
        i += 1
    return " ".join(words[i:])


def _is_declaration(first_line: str, display: str) -> bool:
    """True when the chunk's first line already IS (or starts) the declaration.

    The duplicated name dilutes the average this header is meant to raise, so
    astchunk drops the frame rather than printing it twice. `display` may be a
    multi-line declaration squashed to one line, so the chunk's first line can
    be a strict PREFIX of it (a `where` clause or a trailing `{` on line 2) —
    the same declaration cut in a different place, which still duplicates.
    Modifiers are stripped on both sides: `export class Foo {` and `class Foo`
    are one declaration, and so are `pub async fn f()` and `fn f()`.
    """
    a, b = _strip_modifiers(first_line), _strip_modifiers(display)
    if not a or not b:
        return False
    return a == b or a.startswith(b) or (len(a) >= 20 and b.startswith(a))


def _import_names(node: Any, data: bytes, module: str) -> list[str]:
    """Names a file-level import brings in, per grammar.

    Compact on purpose: the list is one header line (`imports: a, b`), so the
    statement text (often 60+ chars each) is reduced to the identifiers that
    later code actually refers to.
    """
    text = " ".join(data[node.start_byte:node.end_byte].decode("utf-8", "replace").split())
    if module == "tree_sitter_python":
        tail = text.split(" import ", 1)[1] if " import " in text else text.split("import ", 1)[-1]
        out = []
        for part in tail.strip("()").split(","):
            name = part.strip().split(" as ")[-1].strip()
            if name:
                out.append(name.split(".")[-1])
        return out
    if module == "tree_sitter_java":
        tail = text.removeprefix("import ").removesuffix(";")
        tail = tail.removeprefix("static ").strip()
        return [tail.split(".")[-1]]
    if module == "tree_sitter_go":
        tail = text.removeprefix("import").strip().strip("()").strip()
        listed = [p for p in tail.split("\n") if p.strip()]
        out = []
        for part in listed:
            part = part.strip().strip('"').strip("`")
            if not part:
                continue
            out.append(part.split(" ")[0].split("/")[-1])
        return out
    if module == "tree_sitter_rust":
        tail = text.removeprefix("use ").removesuffix(";")
        tail = tail.replace("{", ",").replace("}", ",")
        out = []
        for part in tail.split(","):
            part = part.strip()
            if not part:
                continue
            part = part.split(" as ")[-1].strip()
            out.append(part.split("::")[-1].strip())
        return out
    if module in ("tree_sitter_javascript", "tree_sitter_typescript"):
        head = text.split(" from ", 1)[0]
        head = head.removeprefix("import")
        names = []
        for raw in head.replace("{", " ").replace("}", " ").replace(",", " ").split():
            raw = raw.strip("*")
            if not raw or raw == "as" or raw.startswith("type"):
                continue
            names.append(raw)
        return names[-3:]
    if module == "tree_sitter_c" or module == "tree_sitter_cpp":
        return [text.split(None, 1)[-1].strip('<>"').split("/")[-1]]
    return []


def open_file(text: str, path: str) -> tuple[FileScopes | None, str]:
    """Public parse entry point (tests and the census import this)."""
    return FileScopes.open(text, path)
