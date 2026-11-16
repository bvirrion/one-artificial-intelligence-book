"""Puts the chapter's steps on the import path and names the figure data directory."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
import s01_layout  # noqa: E402, F401  (puts chapters 21 and 18 on the path)
