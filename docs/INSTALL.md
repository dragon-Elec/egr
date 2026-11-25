# Installing the Python front end

`pyegr` is the Python front end to egr. It parses argv, applies the ceremonies,
walks trees, reads SQLite and scans vectors. It does not load a model: the Rust
binary (`egr`) keeps the inference daemons and stays the oracle every parity
test compares against.

The console script is named **`pyegr`**, never `egr`. `egr` on `PATH` is the Rust
binary, and a Python `egr` would shadow it for every test that diffs the port
against the oracle.

## The two commands

```bash
python -m venv ~/.venvs/egr                       # Python 3.12 or newer
~/.venvs/egr/bin/pip install -e /path/to/egr
```

On this box, `python -m venv --system-site-packages ~/.venvs/egr` makes the
install download only the build backend, because numpy, blake3, pydantic and
pathspec are already installed system-wide. The four are declared in
`pyproject.toml`, so a plain venv gets them from the index instead.

What you get: the importable `pyegr` package and one console script, both wired
to `pyegr.cli:main`:

```bash
~/.venvs/egr/bin/pyegr --version
# egr 0.9.1
~/.venvs/egr/bin/pyegr status --json
# {"root":"...","indexed":false,"daemon":{"running":false,...}}
```

`--version` prints `egr 0.9.1`, the same string the Rust binary prints, because
the CLI surface is a port of that contract. The package version in
`pyproject.toml` is `0.1.0`; `pip show pyegr` reports that one. Two numbers, two
owners: the tool identity and the port's own release.

`pip install -e .` is the supported shape. A non-editable install works for
everything that does not touch a model; see "The wheel" below for why.

## The caveat: models live in the daemon

Anything that needs a model connects to a unix socket and asks a running daemon:

```bash
egr serve --detach          # the Rust binary; the Python front end has no serve
```

With no daemon the failure is named and actionable, not silent:

```console
$ pyegr quick 'beta line' /tmp/corpus
{"error":{"message":"no daemon for `quick`: no daemon at /run/user/1000/egr/daemon.sock (FileNotFoundError)",
          "hint":"start one with `egr serve --detach`, or run the Rust oracle"}}
$ echo $?
1
```

Four commands need neither a daemon nor a model, and they are exactly the set the
entry-point parity check drives: `--version`, `status`, `verify`, and
`index --dry-run`.

`--embedder stub` is a model-free embedder for `index` and `search`. It is **not**
a `quick` escape hatch: `quick` rejects it as a usage error (exit 2,
"`--embedder stub` has no effect on `quick`"), and `quick` requires a daemon
whatever judge it is given. Use `quick` only with a daemon running.

If the daemon is up but holds a different model, the error names both sides:

```console
$ pyegr search 'hashmap' --root ~/src
{"error":{"message":"socket ... cannot serve model '...' on ort; it holds: f2llm-80m-q8:..."},
 "hint":"start a daemon that can load that model (`egr serve`), or search the Rust oracle instead"}}
```

## The wheel

```bash
~/.venvs/egr/bin/pip wheel --no-deps . -w /tmp/wheels
```

The wheel is 121,587 B and contains 25 `pyegr/*.py` files plus
`pyegr-0.1.0.dist-info/` (METADATA, WHEEL, entry_points.txt, RECORD). No
`tests/`, no `bench/`, no `models/`, no `docs/` — the file list is the source
tree under `pyegr/` and nothing else.

Installing that wheel non-editably puts `pyegr` in `site-packages`, and the
package resolves model artifacts as `Path(__file__).parents[1]`. So
`--version`, `status` and `verify` work, and `index --dry-run` fails naming the
wrong path:

```console
$ pyegr index /tmp/corpus --dry-run --json
{"error":{"message":"internal error: stat .../site-packages/models/f2llm80/model_int8.onnx for identity hash: [Errno 2] No such file or directory ...",
          "hint":"re-run with the same arguments; if it repeats, this is an egr bug"}}
```

Until artifact resolution stops assuming the checkout, install editable from the
tree. The wheel is for inspection and for redistribution to a machine that will
also have the trees; it is not a standalone artifact.

## Entry-point parity

The console script and `python -m pyegr.cli` are the same function, and the
output is byte-identical on all four model-free commands:

| command | bytes (both entry points) |
|---|---|
| `--version` | `egr 0.9.1\n` |
| `status --json` | one line, `indexed`/`daemon` object |
| `index PATH --dry-run --json` | one line, `dry_run`/`files_seen`/`chunks`/`timings_ms` |
| `verify PATH:LINE --quote ... --json` | one line, `found`/`byte_offset`/`line`/`crlf`/`stale` |

Measured 2026-11-26 against the editable install in
`/tmp/opencode/pack-venv`, 4/4 identical including exit codes.

`status --json` carries live daemon fields (`pid`, `uptime_s`, `rss_mb`,
`requests_served`, per-resident `idle_s`), so that one is only byte-stable when
both runs see the same daemon state. Point `EGR_SOCKET` at a path with nothing
listening and it reports `"running":false` deterministically.
