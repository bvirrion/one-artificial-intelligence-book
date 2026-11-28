"""Puts the chapter's steps/ on the path, so that exercises can import precision_runs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
