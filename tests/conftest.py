"""Pytest configuration shared by all tests.

Adds ``src/`` to ``sys.path``: the ``ocpde`` package is not installed.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
