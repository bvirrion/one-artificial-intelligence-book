"""Puts the chapter's steps/ on the path, so that exercises can import systolic_array."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
