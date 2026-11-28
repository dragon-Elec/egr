"""`EGR_HEADER`: the scope chain a chunk sits inside.

Two properties matter and both are pinned here: the CHAIN (outermost first, 4
spaces per level, declaration text with parameters) and the REFUSALS (no
grammar, unparsable, a long line that breaks piece/line identity, no scope) —
because a header that guesses is worse than no header at all.

`header()` builds the body the way the chunker would for a chunk STARTING at
`line`: the text from that line on. The chain depends on the start line and the
body's first line (dedupe), which is exactly the product's input.
"""

from __future__ import annotations

import pytest

from pyegr.chunker import MAX_PIECE_CHARS
from pyegr.errors import CommandError
from pyegr.symbol_header import FileScopes, header_mode

pytest.importorskip("tree_sitter")


def _scopes(path: str, text: str) -> FileScopes:
    scopes, why = FileScopes.open(text, path)
    assert why == "ok", why
    assert scopes is not None
    return scopes


def body_from(text: str, line: int) -> str:
    return "\n".join(text.split("\n")[line - 1:])


def header(path: str, text: str, line: int, imports: bool = False) -> str:
    return _scopes(path, text).chain(line, body_from(text, line), imports=imports).text


def reason(path: str, text: str, line: int, imports: bool = False) -> str:
    scopes, why = FileScopes.open(text, path)
    if scopes is None:
        return why
    return scopes.chain(line, body_from(text, line), imports=imports).reason


PY = """\
import os

class Garden:
    def count(self, levels: list[int], m: int) -> int:
        total = 0
        for i in levels:
            total += i
        return total + m


def loose(x):
    return x
"""


def test_python_chain_outer_to_inner_with_parameters() -> None:
    assert header("a.py", PY, 5) == (
        "class Garden:\n"
        "    def count(self, levels: list[int], m: int) -> int:"
    )


def test_python_chunk_starting_at_the_declaration_dedupes() -> None:
    # Line 3 is the `class` line itself; the body already carries it.
    assert header("a.py", PY, 3) == ""
    assert reason("a.py", PY, 3) == "deduped"


def test_whole_file_chunk_has_no_enclosing_scope() -> None:
    assert reason("a.py", PY, 1) == "no_scope"


def test_python_imports_line() -> None:
    assert header("a.py", PY, 5, imports=True).splitlines()[-1] == "imports: os"


def test_imports_skipped_when_the_chunk_is_the_import_block() -> None:
    text = "import os\nimport sys\n\nx = 1\n"
    assert reason("b.py", text, 1, imports=True) == "no_scope"


RS = """\
use std::time::Duration;

impl Worker {
    fn run(&self, attempts: u32) -> bool {
        let d = Duration::from_millis(1);
        d.as_millis() > 0
    }
}
"""


def test_rust_impl_and_method() -> None:
    assert header("w.rs", RS, 5) == (
        "impl Worker\n    fn run(&self, attempts: u32) -> bool"
    )


TS = """\
import { Database } from './db'

const handler = async (req: Request) => {
  const row = 1
  return row
}

export class Service {
  async getUser(id: string): Promise<User> {
    return null
  }
}
"""


def test_typescript_arrow_function_uses_its_declarator() -> None:
    assert header("s.ts", TS, 4) == "const handler = async (req: Request) =>"


def test_typescript_method_chain_and_modifier_dedupe() -> None:
    assert header("s.ts", TS, 10) == (
        "class Service\n    async getUser(id: string): Promise<User>"
    )
    # A chunk starting on `export class Service {` must not repeat `class Service`.
    assert header("s.ts", TS, 8) == ""
    assert reason("s.ts", TS, 8) == "deduped"


GO = """\
package main

import "fmt"

type Garden struct {
	levels []int
}

func (g *Garden) count(m int) int {
	fmt.Println(m)
	return m
}
"""


def test_go_method_chain() -> None:
    assert header("m.go", GO, 10) == "func (g *Garden) count(m int) int"


def test_go_type_declaration_keeps_the_type_keyword() -> None:
    assert header("m.go", GO, 6) == "type Garden struct"


JAVA = """\
import java.util.List;

public class Solution {
    public static long solve(int[] levels, int m) {
        long total = 0;
        return total + m;
    }
}
"""


def test_java_class_and_method() -> None:
    assert header("S.java", JAVA, 5) == (
        "public class Solution\n"
        "    public static long solve(int[] levels, int m)"
    )


CPP = """\
namespace g {
class Garden {
 public:
  long long count(const int* levels, int m) {
    return m;
  }
};
}
"""


def test_cpp_namespace_class_function() -> None:
    lines = header("g.cpp", CPP, 5).splitlines()
    assert lines[0] == "namespace g"
    assert lines[1].strip() == "class Garden"
    assert "count(const int* levels, int m)" in lines[2]


def test_no_grammar_is_a_refusal_not_a_guess() -> None:
    scopes, why = FileScopes.open("# title\n\ntext\n", "readme.md")
    assert scopes is None
    assert why == "no_grammar"


def test_long_line_breaks_line_identity_and_is_refused() -> None:
    text = "x = 1\n" + "y" * (MAX_PIECE_CHARS + 1) + "\n"
    scopes, why = FileScopes.open(text, "big.js")
    assert scopes is None
    assert why == "long_line"


def test_parse_error_is_refused() -> None:
    text = "def f(:\n    return 1\n"
    scopes, why = FileScopes.open(text, "broken.py")
    assert scopes is None
    assert why == "parse_failed"


def test_header_mode_reads_and_validates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EGR_HEADER", raising=False)
    assert header_mode() == "off"
    monkeypatch.setenv("EGR_HEADER", "symbol")
    assert header_mode() == "symbol"
    monkeypatch.setenv("EGR_HEADER", "symbol+imports")
    assert header_mode() == "symbol+imports"
    monkeypatch.setenv("EGR_HEADER", "breadcrumb")
    with pytest.raises(CommandError):
        header_mode()
