"""Helpers the exercises share: compile C++ source text into .lab-cache/engine and run it from the chapter."""
import subprocess
from pathlib import Path

from lab.export import engine_dir

CHAPTER = Path(__file__).resolve().parents[1]


def build(source, name, flags=("-O2",)):
    """Compile source text with flags into .lab-cache/engine/inf23-<name>; return the binary's path."""
    src, exe = engine_dir() / f"inf23-{name}.cpp", engine_dir() / f"inf23-{name}"
    src.write_text(source, encoding="utf8")
    subprocess.run(["g++", "-std=c++20", *flags, "-I", str(CHAPTER.parents[1] / "lab" / "engine"), "-o", str(exe),
                    str(src)], check=True)
    return exe


def run(exe):
    """The binary's output, run from the chapter's directory as the steps are."""
    return subprocess.run([str(exe)], cwd=CHAPTER, capture_output=True, text=True, check=True).stdout


def step(name):
    """A step's source text."""
    return (CHAPTER / "steps" / name).read_text(encoding="utf8")
