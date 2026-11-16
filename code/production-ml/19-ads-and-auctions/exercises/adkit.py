"""A step of the chapter run up to a marker, as a module, for the exercises: its data,
model and functions without its printing."""
import contextlib
import io
import sys
import types
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def upto(step: str, marker: str) -> types.ModuleType:
    src = (STEPS / f"{step}.py").read_text(encoding="utf8")
    module = types.ModuleType(step)
    with contextlib.redirect_stdout(io.StringIO()):  # the step's own printing, if any
        exec(compile(src[: src.index(marker)], f"{step}.py", "exec"), module.__dict__)
    return module
