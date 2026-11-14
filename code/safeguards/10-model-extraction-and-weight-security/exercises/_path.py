"""Puts the chapter's steps/ on the path, for the exercises that reuse api, copycat, vault and egress."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
