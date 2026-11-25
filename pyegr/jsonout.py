"""JSON output with fixed decimal places.

The oracle prints numbers at a fixed precision — `-8.0210`, `0.0000`, `1.2300` —
because Rust formats them with `{:.4}` before they reach the wire. Python's
`json.dumps` prints the shortest round-trip form (`-8.021`), so a byte comparison
of two equal values fails on presentation alone.

`json.dumps` cannot express this: its C encoder calls `float.__repr__` directly,
so a float subclass that overrides `repr` is ignored (measured). Hence a small
serialiser here. One implementation, used by every command that emits numbers the
binary formats.
"""

from __future__ import annotations

import json
from typing import Any


class Fixed(float):
    """A float to be printed with exactly ``places`` decimals."""

    __slots__ = ("places",)

    def __new__(cls, value: float, places: int) -> "Fixed":
        # Round the VALUE as well as the text: the oracle's number IS the rounded
        # one, so a parsed comparison must see 0.016393, not 0.016393442….
        obj = super().__new__(cls, float(f"{value:.{places}f}"))
        obj.places = places
        return obj

    def render(self) -> str:
        return f"{float(self):.{self.places}f}"


def dumps(value: Any) -> str:
    """Serialise with Fixed floats honoured; everything else via json.dumps."""
    out: list[str] = []
    _write(value, out)
    return "".join(out)


def _write(value: Any, out: list[str]) -> None:
    match value:
        case Fixed():
            out.append(value.render())
        case bool():  # before int: bool is an int subclass
            out.append("true" if value else "false")
        case None:
            out.append("null")
        case int():
            out.append(str(value))
        case float():
            # A plain float keeps json's shortest form, which is what the oracle
            # prints for the fields it does not format.
            out.append(json.dumps(value))
        case str():
            out.append(json.dumps(value, ensure_ascii=False))
        case dict():
            out.append("{")
            first = True
            for key, item in value.items():
                if not first:
                    out.append(",")
                first = False
                out.append(json.dumps(str(key), ensure_ascii=False))
                out.append(":")
                _write(item, out)
            out.append("}")
        case list() | tuple():
            out.append("[")
            for index, item in enumerate(value):
                if index:
                    out.append(",")
                _write(item, out)
            out.append("]")
        case _:
            # Anything else is the caller's bug: json.dumps would silently call
            # str() on it through `default`, which hides the shape error.
            raise TypeError(f"{type(value).__name__} has no JSON form: {value!r}")
