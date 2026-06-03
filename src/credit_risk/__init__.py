"""Package root.

Exposes `PROJECT_ROOT`: the absolute path to the project root,
derived from this file's location. Any module that needs to resolve
a project-relative path (data files, fixtures, configs) imports this
constant instead of hard-coding a CWD-relative string. This is what
lets experiment scripts run from any CWD without breaking.

This works because the package is installed in **editable** mode;
`__file__` points back into the source tree at
`<root>/src/credit_risk/__init__.py`, so `parents[2]` is the project
root.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
