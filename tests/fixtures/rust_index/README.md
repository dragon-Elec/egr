# Rust-written store fixture

`index.db` and `vectors.bin` were produced by **egr 0.9.1**
(`/media/ray/data/maintainance/basic-RE/egr/target/release/egr`) over `../tree`:

```sh
cd tests/fixtures
EGR_NO_DAEMON=1 ../../../target/release/egr index tree --embedder stub --json
cp tree/egr/index.db tree/egr/vectors.bin rust_index/
rm -rf tree/egr
```

`golden.json` is the same database read back row by row: the full
`sqlite_master` dump, every `meta`/`files`/`chunks` row with its FTS body, and
the EGR2 header plus rowid map. It is the oracle for the tests that run without
a binary.

The stored `path` values are absolute paths of the checkout that produced the
file (`index` canonicalises its target). They are fixture data, not local
filesystem requirements: no test stats those paths. Regenerating in a different
checkout changes them, so regenerate `golden.json` in the same commit as the
artifacts or the parity test will fail loudly.
