"""Load a step of this chapter by name, for the exercise scripts."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
if str(STEPS) not in sys.path:
    sys.path.insert(0, str(STEPS))


def step(name):
    spec = importlib.util.spec_from_file_location(name, STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module
