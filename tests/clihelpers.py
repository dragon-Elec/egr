"""In-process CLI runs for the parity suites.

``pyegr.cli.main`` returns the exit code and writes to the streams it is handed,
so a test can assert exact bytes without paying a spawn. Measured 2026-11-26 on
this box: ``python -m pyegr search`` costs **149 ms** wall (interpreter start
plus numpy/imports), the same call in process costs **5 ms**. The oracle side
still spawns; only the port moves in process.

Two things a spawn gave us for free and this keeps:

* a scrubbed environment — every parity test that spawns the oracle strips
  ``EGR_*`` and ``ORT_DYLIB_PATH``, so the port must see that same clean env
  rather than whatever the pytest process inherited;
* real stream capture — a branch that writes to ``sys.stdout`` instead of the
  injected stream still lands in the buffer, so ``assert ... in stderr`` cannot
  silently start passing against an empty string.
"""

from __future__ import annotations

import contextlib
import io
import os
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass

from pyegr import cli


@contextlib.contextmanager
def scrubbed_env(extra: Mapping[str, str] | None = None) -> Generator[None]:
    """Run with every ``EGR_*`` knob and ``ORT_DYLIB_PATH`` removed.

    Restores the environment exactly, including variables the call added, so a
    test cannot leak a knob into the next one.
    """
    saved = dict(os.environ)
    try:
        for key in [
            key
            for key in os.environ
            if key.startswith("EGR_") or key == "ORT_DYLIB_PATH"
        ]:
            del os.environ[key]
        if extra:
            os.environ.update(extra)
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


@dataclass(frozen=True, slots=True)
class CliResult:
    """The three fields of ``subprocess.CompletedProcess`` these tests read."""

    returncode: int
    stdout: str
    stderr: str


def run_cli(
    argv: Sequence[str],
    *,
    env_extra: Mapping[str, str] | None = None,
    clean: bool = True,
) -> CliResult:
    """Run the port in process and capture what it printed.

    ``clean=False`` keeps the ambient environment, for the contract tests that
    drive knobs through ``monkeypatch`` on purpose.
    """
    out, err = io.StringIO(), io.StringIO()
    with contextlib.ExitStack() as stack:
        if clean:
            stack.enter_context(scrubbed_env(env_extra))
        stack.enter_context(contextlib.redirect_stdout(out))
        stack.enter_context(contextlib.redirect_stderr(err))
        code = cli.main(list(argv), stdout=out, stderr=err)
    return CliResult(returncode=code, stdout=out.getvalue(), stderr=err.getvalue())
