"""Make the chapter's steps importable from an exercise script."""
import sys
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
if str(STEPS) not in sys.path:
    sys.path.insert(0, str(STEPS))
