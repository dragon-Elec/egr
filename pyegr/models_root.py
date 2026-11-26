"""Where model artifacts live, resolved once for every caller.

A wheel install puts ``pyegr/`` in ``site-packages``, so ``Path(__file__).parents[1]``
is not the checkout and ``models/`` does not exist beside it. The resolver below
is the only place that answers "which directory holds f2llm80/, hs-rerank-1/ and
potion/", in this order:

1. ``EGR_MODELS_DIR`` — explicit, so a wheel user names the directory directly.
   Set but not a directory is a refusal, never a fall-through: a different
   directory would hash different weights and silently change the model identity
   the swap gate compares.
2. ``<checkout>/models`` when ``pyegr/`` sits in a source tree (a
   ``pyproject.toml`` one level up), so an editable install is unchanged.
3. ``$XDG_DATA_HOME/egr/models`` (``~/.local/share/egr/models`` when the
   variable is unset or relative) — the per-user location a wheel-only install
   can populate.
4. A named refusal listing every path tried and the variable to set. Never a
   bare ``stat`` failure surfaced as ``internal error``.
"""

from __future__ import annotations

import os
from pathlib import Path

from .errors import CommandError

#: The one knob. Per-model overrides (``EGR_POTION_DIR``, ``EGR_HS1_DIR``) still
#: win for their own artifact, because they were the documented escape hatch
#: before a shared root existed.
ENV = "EGR_MODELS_DIR"


class ModelsRootError(CommandError):
    """No usable models directory, or an explicit one that does not exist.

    Command-level (exit 1), rendered by the one JSON envelope, because it is a
    well-formed invocation whose data is missing — not a usage error.
    """


def _checkout_models() -> Path | None:
    """``<checkout>/models`` when this package sits in a source tree.

    Both markers are required: ``pyproject.toml`` alone also matches an
    unrelated project that vendored ``pyegr/``, and ``models/`` alone is what
    site-packages would need to fake by accident.
    """
    root = Path(__file__).resolve().parents[1]
    if (root / "pyproject.toml").is_file() and (root / "models").is_dir():
        return root / "models"
    return None


def _xdg_models() -> Path:
    raw = os.environ.get("XDG_DATA_HOME", "").strip()
    if raw and Path(raw).is_absolute():
        base = Path(raw)
    else:
        base = Path.home() / ".local" / "share"
    return base / "egr" / "models"


def models_root() -> Path:
    """The directory that holds the model subdirectories, or a named refusal."""
    tried: list[str] = []
    raw = os.environ.get(ENV, "").strip()
    if raw:
        explicit = Path(raw).expanduser()
        if explicit.is_dir():
            return explicit
        raise ModelsRootError(
            f"{ENV}={explicit} is not a directory",
            hint=f"point {ENV} at the directory holding f2llm80/, hs-rerank-1/ "
            "and potion/ (for a checkout that is <repo>/models), or unset it",
        )
    tried.append(f"{ENV} (unset)")

    checkout = _checkout_models()
    if checkout is not None:
        return checkout
    beside = Path(__file__).resolve().parents[1] / "models"
    tried.append(f"{beside} (no pyproject.toml beside pyegr/)")

    xdg = _xdg_models()
    if xdg.is_dir():
        return xdg
    tried.append(f"{xdg} (absent)")

    raise ModelsRootError(
        "no models directory: tried " + "; ".join(tried),
        hint=f"set {ENV} to the directory that holds f2llm80/, hs-rerank-1/ and "
        f"potion/, or install the artifacts under {xdg}",
    )


__all__ = ["ENV", "ModelsRootError", "models_root"]
