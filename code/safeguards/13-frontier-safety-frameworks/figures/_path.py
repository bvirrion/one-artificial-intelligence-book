"""Puts the chapter's steps/ on the path, for the figures that reuse the cached run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
