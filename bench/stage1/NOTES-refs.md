# Vendored references — what we take, why

Read 2026-11-27 from `/media/ray/data/maintainance/basic-RE/egr/.slim/clonedeps/repos/`.
Nothing is imported; no chunker is replaced. Our boundaries are inside the digest.

## `Nugine_astchunk/src/formatter/contextual.rs`

**Take** the header shape and its exact layout: `'''` on its own line, then the
path (omitted when empty), then one line per scope frame with 4 spaces of indent
per depth level, then `'''` and the body — `build_contextual_text`
(lines 71-96). **Refuse** the chunker and the `ScopeFrame` model; we adapt only
the formatting function and keep our line-window boundaries. **The detail that
bites**: the header is concatenated in the formatter, *after* chunk boundaries
were already chosen, so a chunk sized to the cap grows past it — and the test at
line 152 shows the closing `'''` is followed by exactly one `\n`, no blank line,
which means any byte-comparison against their output depends on that one byte.

## `yilinjz_astchunk/src/astchunk/astchunk_builder.py`

**Take** the two ideas, not the code: chunk expansion is a separate, off-by-default
flag (`chunk_expansion`, `convert_windows_to_chunks` lines 231-270) and its header
is the same `'''`-wrapped block with the file path and one indented line per
ancestor. **Refuse** the numpy-cumsum window assignment, the merge pass and the
overlap pass; that is a second chunker and would move every banked number.
**The detail that bites**: expansion runs in `convert_windows_to_chunks` at line
265, i.e. *after* the window was bounded by `max_chunk_size`, so the emitted text
is header + a maximal window — the header silently overflows the cap the caller
asked for. Their ancestors are tab-indented (`astchunk.py:180`), the Rust one is
4-space indented; two "identical" implementations already disagree on bytes.

## `supermemoryai_code-chunk/packages/code-chunk`

**Take** the multi-axis context block (`src/context/format.ts`): path reduced to
its last 3 segments, `# Scope: A > B` built from the ancestor chain, `# Defines:`
for signatures in the chunk, `# Uses:` for up to 10 imports, and before/after
sibling names. **Refuse** their chunking/merge/overlap modes and the `# ...`
echo of the previous chunk, which duplicates text and inflates the embedding
input. **The detail that bites**: `getScopeForRange` (`src/context/index.ts`)
resolves scope from `byteRange.start` only, so a chunk that begins mid-statement
gets the *innermost* frame and no top-level identity — the exact failure this
stage is meant to fix; and their sibling labels read inverted (`beforeSiblings`
printed as `# After:`, `afterSiblings` as `# Before:`), a trap to not copy blind.
