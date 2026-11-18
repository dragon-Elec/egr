"""egr-mcp: FastMCP (stdio) server wrapping the `egr` hybrid search CLI."""

from __future__ import annotations

from .client import (
    BODY_CHAR_LIMIT,
    EgrBinaryMissingError,
    EgrClient,
    EgrCommandError,
    EgrError,
    EgrJsonError,
    EgrTimeoutError,
    EgrUsageError,
)

__version__ = "0.1.0"

__all__ = [
    "BODY_CHAR_LIMIT",
    "EgrBinaryMissingError",
    "EgrClient",
    "EgrCommandError",
    "EgrError",
    "EgrJsonError",
    "EgrTimeoutError",
    "EgrUsageError",
    "__version__",
]
