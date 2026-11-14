"""Shared by the exercises: run a step of this chapter and return its names, output hidden."""
import contextlib
import io
import runpy
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
ROOT = Path(__file__).resolve().parents[4]


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(STEPS / name), run_name="exercise")
