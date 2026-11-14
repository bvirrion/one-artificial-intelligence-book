"""Shared by the exercises: the steps on the path, and s05's service and suite loaded without
printing."""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    with redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / step), run_name="exercise")
