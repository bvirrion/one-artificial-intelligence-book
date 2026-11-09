"""Helpers the exercises share: compile the chapter's C++ model or a variant of it, and time it."""
import os
import subprocess
from pathlib import Path

from lab.export import engine_dir

CHAPTER = Path(__file__).resolve().parents[1]
SOURCE = (CHAPTER / "steps" / "s08_forward.cpp").read_text(encoding="utf8")
FAST = ["-O3", "-march=haswell", "-ffast-math"]


def build(source, flags, name):
    """Compile source text with flags into .lab-cache/engine/<name>; return the binary's path."""
    src, exe = engine_dir() / f"{name}.cpp", engine_dir() / name
    src.write_text(source, encoding="utf8")
    subprocess.run(["g++", "-std=c++20", *flags, "-I", str(CHAPTER.parents[1] / "lab" / "engine"), "-o", str(exe),
                    str(src)], check=True)
    return exe


def run(exe, weights="base", *args):
    """The binary's output with OAI_TIME set: (the first and last 6 tokens, ms per token)."""
    out = subprocess.run([str(exe), str(engine_dir() / f"{weights}.oaiw"), *args], capture_output=True, text=True,
                         check=True, env={**os.environ, "OAI_TIME": "1"}).stdout.splitlines()
    return out[0].split(":")[1].split(), float(out[-1].split()[0])
