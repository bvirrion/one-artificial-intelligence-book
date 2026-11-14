"""Puts the chapter's steps/ on the path, so exercises import robust and swaps as the steps do."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
