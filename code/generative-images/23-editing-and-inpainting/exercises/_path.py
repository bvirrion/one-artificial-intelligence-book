"""Puts the chapter's steps (and through them chapters 21 and 18) on the import path."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s01_partial  # noqa: E402, F401
