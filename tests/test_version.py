"""The CLI version string and the package metadata must not drift.

`egr --version` is the tool identity: egr-mcp parses it with
``parse_egr_version`` and refuses anything below its ``MIN_EGR_VERSION``
(0.5.0), and the bench harness records it beside every oracle run. The package
version is the same number because this repo ships the front end and the oracle
together; one line in ``pyproject.toml`` and one constant here, held equal.
"""

from __future__ import annotations

import pathlib
import tomllib

from pyegr.cli import VERSION

REPO = pathlib.Path(__file__).resolve().parents[1]


def test_cli_version_matches_package_metadata() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    assert VERSION == f"egr {project['version']}"
