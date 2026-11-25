"""One module per CLI verb, plus :mod:`pyegr.commands.shared` for the helpers
two or more of them use.

The import arrow points one way: :mod:`pyegr.cli` owns the parser and imports
every module here; no module here imports ``pyegr.cli`` back. That is what keeps
``python -m pyegr.cli`` working with no cycle.

A handler keeps the name the parser calls it by (``_cmd_status``), so the
dispatch table in ``cli.py`` reads exactly as it did before the split.
"""
