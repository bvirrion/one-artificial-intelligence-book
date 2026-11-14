"""Puts the chapter's steps/ on the path, for the figures and exercises that reuse the project."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
