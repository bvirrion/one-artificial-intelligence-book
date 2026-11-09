"""Puts the chapter's steps on the path, so an exercise can import them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "steps"))
