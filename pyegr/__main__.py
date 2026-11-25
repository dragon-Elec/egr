"""``python -m pyegr``: the same entry point as the console script.

Kept as a two-line shim because the parity harness drives the CLI as
``python -m pyegr <verb> ...`` and only the console script existed.
"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
