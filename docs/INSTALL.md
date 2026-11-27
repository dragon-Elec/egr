# Installing the Python front end

`pyegr` is the front end you run. It parses argv, applies the ceremonies, walks
trees, reads SQLite and scans vectors. It does not load a model: inference lives
in the Rust `egr-gpu` daemon, which `serve`/`--check-burn` exec and which every
verb starts when no daemon answers. In a checkout, `./egr` is this package;
`./oracle-egr` is the Rust implementation of the same argv, kept only as the
parity oracle and deleted at rc1 (`docs/REMOVAL-rust.md`).

The console script a venv install creates is named **`pyegr`**. The checkout
launcher is `./egr`; `egr` on `PATH` in a venv install is still whichever
`pyegr` entry point you installed, so a script that needs the oracle must call
it explicitly rather than rely on PATH order.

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
# egr 0.9.2
~/.venvs/egr/bin/pyegr status --json
# {"root":"...","indexed":false,"daemon":{"running":false,...}}
```

`--version` prints `egr 0.9.2`, the same string the Rust binary prints, and
`pyproject.toml` carries `0.9.2` for the package too. One number: this repo
ships the front end and the oracle together, so the port's release is the
tool's release. `pip show pyegr` and `pyegr --version` therefore agree.

The string is parsed, not just displayed: `egr-mcp` runs
`parse_egr_version` on it and refuses a binary below `MIN_EGR_VERSION` (0.5.0),
so a package version of `0.1.0` would have made a fully capable front end fail
that floor. `bench/tools/capture_wire_frames.py` and
`make_search_cli_golden.py` record the same line beside each oracle run.

`pip install -e .` is the supported development shape; a non-editable install
needs a models root, described under "The wheel" below.

## The caveat: models live in the daemon

Anything that needs a model connects to a unix socket and asks a running daemon.
With no daemon listening, the verb starts one first (`egr-gpu serve --detach
--no-warm --idle 300 --socket <the socket it would have used>`) and attaches; a
started-then-attached call is the normal cold path, measured at 11.3 s for
`quick` on `probe/corpus` (spawn plus the judge's first load) against 0.45 s for
the next call.

When the spawn cannot happen at all — a wheel install with no `egr-gpu` — the
failure is named and actionable, not silent:

```console
$ pyegr quick 'beta line' /tmp/corpus
{"error":{"message":"cannot find `egr-gpu`: it is the inference daemon and it is a separate binary",
          "hint":"set EGR_GPU_BIN to the built `egr-gpu`, or build it (cargo build --release --workspace)"}}
$ echo $?
1
```

Four commands need neither a daemon nor a loaded model, and they are exactly the
set the entry-point parity check drives: `--version`, `status`, `verify`, and
`index --dry-run`. `index --dry-run` still reads the artifact files to hash them
into `model` (no inference, no daemon), so it needs the models root described
under "The wheel"; the other three need nothing.

`quick --no-daemon` is the escape hatch when no daemon can run: the potion static
filter is read and gathered in Python, and the judge runs in an
`egr-gpu --oneshot` child that loads the scorer, answers one request and exits.
Nothing is left behind. It needs the models root (potion plus `hs-rerank-1/`) and
the `egr-gpu` binary — `EGR_GPU_BIN`, else the one beside the `egr` on PATH:

```console
$ pyegr quick 'beta line' /tmp/corpus --no-daemon
... 5 hits ...
```

The cost is stated rather than hidden: every run pays the judge's load.
Measured 2026-11-26 on `probe/corpus`, k=5, hs1 on Vulkan, judge ms: **5,281-7,084
one-shot** (total 5,385-7,360) against **197 warm / 5,340 cold on a daemon**
(total 254 / 5,603). `search` and `index` still need a daemon for a real model:
the one-shot child answers `Score` only, so both refuse `--no-daemon` by name
unless the work needs no embed (`--embedder stub`, or `--vector-weight 0`).

`--embedder stub` is a model-free embedder for `index` and `search`. It is **not**
a `quick` escape hatch: `quick` rejects it as a usage error (exit 2,
"`--embedder stub` has no effect on `quick`"); `quick` needs either a daemon or
`--no-daemon` with the staged artifacts above.

If the daemon is up but holds a different model, the error names both sides:

```console
$ pyegr search 'hashmap' --root ~/src
{"error":{"message":"socket ... cannot serve model '...' on ort; it holds: f2llm-80m-q8:..."},
 "hint":"start a daemon that can load that model (`egr serve`), or search the Rust oracle instead"}}
```

## The wheel

```bash
pip wheel --no-deps . -w /tmp/wheels
pip install /tmp/wheels/pyegr-0.9.2-py3-none-any.whl
```

Measured 2026-11-26: 139,894 B, 35 `pyegr/*.py` files plus
`pyegr-0.9.2.dist-info/` (METADATA, WHEEL, entry_points.txt, RECORD). No
`tests/`, no `bench/`, no `models/`, no `docs/` — the weights are not packaged.
A wheel install therefore needs a models directory; the editable install beside
a checkout gets one for free.

### Where model artifacts are found

One resolver, `pyegr/models_root.py`, answers this for `index`, `search`,
`quick` and the identity hash. Priority:

| # | source | who it serves |
|---|---|---|
| 1 | `EGR_MODELS_DIR` | a wheel install, or any explicit choice |
| 2 | `<checkout>/models` | a source tree (`pyproject.toml` beside `pyegr/`); the editable install needs no setting |
| 3 | `$XDG_DATA_HOME/egr/models`, else `~/.local/share/egr/models` | a per-user install |
| 4 | refusal | names every path tried and `EGR_MODELS_DIR` |

`EGR_MODELS_DIR` points at the directory HOLDING `f2llm80/`, `hs-rerank-1/` and
`potion/` — for a checkout that is `<repo>/models`. Set but not a directory is a
refusal, never a fall-through to the next candidate: a different directory has
different weight bytes, and hashing them would change the `model` identity the
index swap gate compares. The per-model variables `EGR_POTION_DIR` and
`EGR_HS1_DIR` still override their own artifact.

```console
$ EGR_MODELS_DIR=~/src/egr/models pyegr index --dry-run --json /tmp/corpus
{"dry_run":true,"wrote":false,...,"model":"f2llm-80m-q8:0353bb5e2d78444a:ce977380530921bc",...}
$ echo $?
0
```

With no artifact anywhere the failure is one object on stdout and exit 1:

```console
$ pyegr index --dry-run --json /tmp/corpus
{"error":{"message":"no models directory: tried EGR_MODELS_DIR (unset); /.../site-packages/models (no pyproject.toml beside pyegr/); /home/ray/.local/share/egr/models (absent)","hint":"set EGR_MODELS_DIR to the directory that holds f2llm80/, hs-rerank-1/ and potion/, or install the artifacts under /home/ray/.local/share/egr/models"}}
$ echo $?
1
```

A weights directory that exists but lacks one model names the missing files and
the variable, in the same envelope:

```console
$ pyegr index --dry-run --json /tmp/corpus
{"error":{"message":"model artifacts for 'f2llm' are missing: /mnt/models/f2llm80/model_int8.onnx","hint":"stage them under /mnt/models/f2llm80/, or point EGR_MODELS_DIR at the directory that holds f2llm80/"}}
```

## Entry-point parity

The console script and `python -m pyegr.cli` are the same function, and the
output is byte-identical on all four model-free commands:

| command | bytes (both entry points) |
|---|---|
| `--version` | `egr 0.9.2\n` |
| `status --json` | one line, `indexed`/`daemon` object |
| `index PATH --dry-run --json` | one line, `dry_run`/`files_seen`/`chunks`/`timings_ms` |
| `verify PATH:LINE --quote ... --json` | one line, `found`/`byte_offset`/`line`/`crlf`/`stale` |

Measured 2026-11-26 against the editable install in
`/tmp/opencode/pack-venv`, 4/4 identical including exit codes.

`status --json` carries live daemon fields (`pid`, `uptime_s`, `rss_mb`,
`requests_served`, per-resident `idle_s`), so that one is only byte-stable when
both runs see the same daemon state. Point `EGR_SOCKET` at a path with nothing
listening and it reports `"running":false` deterministically.

## Run from the checkout, with nothing installed

The supported shape while the project is isolated from system directories. The
repo root carries three launchers, and they pin everything that would otherwise
be ambiguous:

```sh
./egr --version                 # the product: Python front end, weights from ./models
./egr quick "..." <tree> --json # no install, no XDG, no ~/.local; spawns egr-gpu
./oracle-egr --version          # the Rust oracle, for parity only
./egr-py --version              # alias for ./egr, kept one release
```

`./egr` sets `PYTHONPATH=<checkout>` (first, so another `pyegr` cannot win),
`EGR_MODELS_DIR=<checkout>/models`, `EGR_GPU_BIN=<target>/<profile>/egr-gpu` and
`EGR_SOCKET=<checkout>/.run/daemon.sock` before exec, because a shared target dir
can carry another worktree's compiled-in root and the default socket is
ambient state. Point the build elsewhere with `EGR_TARGET_DIR` / `EGR_PROFILE`;
point the daemon elsewhere with `EGR_GPU_BIN` — the launcher honours it when
checking that the binary exists. `./oracle-egr` pins the same three paths for
the Rust binary.

Installing into `~/.local/bin` still works (`install -m755 ...`) but is optional:
the daemon is found beside the front end either way, and the launchers exist so
nobody has to remember that.

## A frozen release beside a moving tree

Two launchers, two jobs:

| launcher | runs | changes |
|---|---|---|
| `./egr` | the Python front end in this checkout (`pyegr/`), plus whatever `egr-gpu` was compiled last | every edit to `pyegr/`; every build for the daemon |
| `./oracle-egr` | the Rust binary compiled last | every build |
| `releases/<version>/run` | the binaries recorded in that release's manifest | only when a release is cut |

`releases/<version>/bin/` is gitignored — 218 MB of binaries do not belong in history —
while `MANIFEST.md` and `run` are tracked. So the release is a fact in git and the
artifact on disk can be proven identical by hash. Cutting one is: copy the built pair
into `releases/<next>/bin/`, write the manifest, commit. Old releases stay; they are the
only way to answer "did this used to work?".
