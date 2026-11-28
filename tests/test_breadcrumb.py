"""`EGR_CONTEXT=breadcrumb` / `breadcrumb+path`: the walker and the block.

The walker is the part that is easy to get wrong — a `#` inside a fenced block
is code — so it is pinned here on small files rather than through a corpus run.
"""

from __future__ import annotations

from pyegr.breadcrumb import NO_HEADINGS, HeadingMap, block, breadcrumb_for
from pyegr.context_text import ContextPlan, context_text, leg_texts

MARKDOWN = """# Title

Intro.

```bash
# this is a comment, not a heading
export X=1
```

## Install

### From source

Run make.
"""

TOML = """[package]
name = "egr"

[profile.release]
lto = "thin"

[profile.iterate.lto]
x = 1
"""

YAML = """name: ci
on:
  push:
mean: 1
scalar: |
  not: a key
"""

INI = """[general]
a = 1

[network]
b = 2
"""


def test_markdown_headings_above_a_line() -> None:
    heads = breadcrumb_for("docs/INSTALL.md", MARKDOWN)
    # Line 1 is the h1 itself; the block that starts at 2 is under it.
    assert heads.at(2) == ("Title",)
    # Line 10 is `## Install`, so a chunk starting there is under Title only.
    assert heads.at(10) == ("Title",)
    assert heads.at(11) == ("Title", "Install")
    assert heads.at(13) == ("Title", "Install", "From source")


def test_a_hash_inside_a_fence_is_not_a_heading() -> None:
    heads = breadcrumb_for("docs/INSTALL.md", MARKDOWN)
    # The `# this is a comment` line is line 6; nothing named after it exists.
    assert "this is a comment, not a heading" not in {t for _, _, t in heads.marks}
    assert heads.at(8) == ("Title",)


def test_atx_closing_hashes_are_not_part_of_the_title() -> None:
    heads = breadcrumb_for("a.md", "## Install ##\ntext\n")
    assert heads.at(2) == ("Install",)


def test_setext_underline_is_not_a_heading() -> None:
    heads = breadcrumb_for("a.md", "Title\n=====\ntext\n")
    assert heads.at(3) == ()


def test_toml_tables_are_a_dotted_path() -> None:
    heads = breadcrumb_for("Cargo.toml", TOML)
    assert heads.at(4) == ("package",)
    assert heads.at(7) == ("profile", "release")
    assert heads.at(8) == ("profile", "iterate", "lto")


def test_yaml_top_level_keys_only() -> None:
    heads = breadcrumb_for("ci.yaml", YAML)
    assert heads.at(3) == ("on",)  # `on:` at column 0 replaces `name`
    assert heads.at(5) == ("mean",)
    # A block scalar's indented `not:` is content, not a key.
    assert heads.at(6) == ("scalar",)


def test_ini_sections_are_one_level() -> None:
    heads = breadcrumb_for("app.ini", INI)
    assert heads.at(3) == ("general",)
    assert heads.at(5) == ("network",)


def test_a_non_sectioned_file_has_no_breadcrumb() -> None:
    assert breadcrumb_for("src/main.rs", "fn main() {}\n") is NO_HEADINGS
    assert breadcrumb_for("README", "# Title\n").at(2) == ()


def test_block_is_empty_when_there_is_nothing_to_say() -> None:
    assert block((), None, "body") == ""
    assert block(HeadingMap(()).at(1), None, "body") == ""


def test_block_renders_one_line_per_level_indented() -> None:
    assert block(("Title", "Install", "From source"), None, "body") == (
        "'''\nTitle\n    Install\n        From source\n'''\n"
    )


def test_block_dedupes_a_heading_the_body_already_starts_with() -> None:
    body = "### From source\nRun make."
    assert block(("Title", "Install", "From source"), None, body) == (
        "'''\nTitle\n    Install\n'''\n"
    )


def test_context_breadcrumb_matches_the_reference_format() -> None:
    got = context_text(
        "body",
        "/r/docs/INSTALL.md",
        "/r",
        "breadcrumb",
        breadcrumb=("Install", "From source"),
    )
    assert got == "'''\nInstall\n    From source\n'''\nbody"


def test_context_breadcrumb_path_puts_the_relative_path_first() -> None:
    got = context_text(
        "body",
        "/r/docs/INSTALL.md",
        "/r",
        "breadcrumb+path",
        breadcrumb=("Install",),
    )
    assert got == "'''\ndocs/INSTALL.md\nInstall\n'''\nbody"


def test_context_breadcrumb_without_one_is_the_identity() -> None:
    assert context_text("body", "/r/a.md", "/r", "breadcrumb") == "body"
    assert context_text("body", "/r/a.md", "/r", "breadcrumb+path") == (
        "'''\na.md\n'''\nbody"
    )


def test_leg_texts_carries_each_chunks_own_breadcrumb() -> None:
    class Chunk:
        def __init__(self, body: str, path: str, heads: tuple[str, ...]) -> None:
            self.body, self.path, self.breadcrumb = body, path, heads

    chunks = [
        Chunk("alpha", "/r/a.md", ("One",)),
        Chunk("beta", "/r/b.md", ("Two", "Deeper")),
    ]
    static, fts = leg_texts(ContextPlan(mode="breadcrumb", legs="static+fts"), chunks, "/r")
    assert static[0] == "'''\nOne\n'''\nalpha"
    assert static[1] == "'''\nTwo\n    Deeper\n'''\nbeta"
    assert fts is static
