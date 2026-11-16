"""The chapter's outputs and its figdata directory."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def table(step, pattern):
    """Every match of pattern in a step's captured output."""
    return re.findall(pattern, (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8"))
