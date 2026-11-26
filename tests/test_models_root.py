"""Model-root resolution: the priority order and the two refusals.

The defect these pin: a wheel install resolved ``Path(__file__).parents[1]`` to
``site-packages`` and ``index --dry-run`` died as ``internal error: stat ...``.
Every priority below is asserted with the environment the caller would have.

The source-tree arm runs for real (this checkout has ``pyproject.toml`` beside
``models/``); the XDG arm patches ``_checkout_models`` to behave like a wheel
install, because a test cannot move its own ``pyegr/`` out of the tree.
"""

from __future__ import annotations

import pathlib

import pytest

from pyegr.identity import known_model_id
from pyegr.models_root import ENV, ModelsRootError, models_root

REPO = pathlib.Path(__file__).resolve().parents[1]


def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv("EGR_HS1_DIR", raising=False)
    monkeypatch.delenv("EGR_POTION_DIR", raising=False)


def test_explicit_env_wins(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(monkeypatch)
    monkeypatch.setenv(ENV, str(tmp_path))
    assert models_root() == tmp_path


def test_explicit_env_that_is_not_a_directory_refuses(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No fall-through: another directory would hash different weights."""
    _isolate(monkeypatch)
    missing = tmp_path / "nope"
    monkeypatch.setenv(ENV, str(missing))
    with pytest.raises(ModelsRootError) as excinfo:
        models_root()
    assert str(missing) in excinfo.value.message
    assert ENV in excinfo.value.message
    assert ENV in excinfo.value.hint


def test_source_checkout_wins_over_xdg(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The editable install is unchanged: no env needed beside a checkout."""
    _isolate(monkeypatch)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert models_root() == REPO / "models"


def test_xdg_data_home_is_the_wheel_fallback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(monkeypatch)
    monkeypatch.setattr("pyegr.models_root._checkout_models", lambda: None)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    (tmp_path / "egr" / "models").mkdir(parents=True)
    assert models_root() == tmp_path / "egr" / "models"


def test_relative_xdg_data_home_is_ignored(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(monkeypatch)
    monkeypatch.setattr("pyegr.models_root._checkout_models", lambda: None)
    monkeypatch.setenv("XDG_DATA_HOME", "relative/share")
    monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)
    (tmp_path / ".local" / "share" / "egr" / "models").mkdir(parents=True)
    assert models_root() == tmp_path / ".local" / "share" / "egr" / "models"


def test_no_models_anywhere_names_every_tried_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(monkeypatch)
    monkeypatch.setattr("pyegr.models_root._checkout_models", lambda: None)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    with pytest.raises(ModelsRootError) as excinfo:
        models_root()
    message = excinfo.value.message
    assert ENV in message
    assert str(tmp_path / "egr" / "models") in message
    assert ENV in excinfo.value.hint


def test_missing_weights_name_the_variable_not_a_bare_stat(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old failure escaped as `internal error: stat <path>`; identity must
    name the artifact and the knob."""
    _isolate(monkeypatch)
    monkeypatch.setattr("pyegr.models_root._checkout_models", lambda: None)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    (tmp_path / "egr" / "models" / "f2llm80").mkdir(parents=True)
    with pytest.raises(ModelsRootError) as excinfo:
        known_model_id("f2llm")
    assert "model_int8.onnx" in excinfo.value.message
    assert ENV in excinfo.value.hint
