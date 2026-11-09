"""The chapter's steps, loaded from the chapter's directory, whatever the working directory."""
import os
import runpy
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


def step(name):
    return runpy.run_path(f"steps/{name}.py")
