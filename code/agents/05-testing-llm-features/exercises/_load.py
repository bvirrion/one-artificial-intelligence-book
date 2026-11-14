"""Shared by the exercises: s05's suite, feature and gate, loaded without printing."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
with redirect_stdout(io.StringIO()):
    S05 = runpy.run_path(str(STEPS / "s05_gate.py"), run_name="exercise")
