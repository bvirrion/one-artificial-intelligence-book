"""Paths shared by the exercises: the chapter's steps, compiled into a temporary directory."""
import subprocess
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def build(src, flags, out, replace=()):
    """Compile steps/<src>, after replacing each (old, new) in its text; returns the executable."""
    text = (STEPS / src).read_text(encoding="utf8")
    for old, new in replace:
        if old not in text:
            raise ValueError(f"{old!r} not in {src}")
        text = text.replace(old, new)
    source = Path(out).with_suffix(".cpp")
    source.write_text(text, encoding="utf8")
    subprocess.run(["g++", "-std=c++20", *flags, "-o", str(out), str(source)], check=True)
    return out
