"""Shared by the exercises: the chapter's harden module, from the steps."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import harden  # noqa: E402,F401
