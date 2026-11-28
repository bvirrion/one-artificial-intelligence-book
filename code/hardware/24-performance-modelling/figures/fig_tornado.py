"""Writes figdata/hardware/24-performance-modelling/tornado.csv from s09's captured output: each
input's step at 0.75x and 1.25x, in s09's order, with y counting down. A model; reads only."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/24-performance-modelling"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s09_sensitivity.txt").read_text(encoding="utf8")
base = float(re.search(r"predicted step ([\d.]+) ms", text).group(1))
rows = re.findall(r"^(.+?) +([\d.]+) ms +([\d.]+) ms +swing", text, re.M)
lines = [f"{len(rows) - i},{name.strip()},{min(float(a), float(b)):.1f},{max(float(a), float(b)):.1f},{base}"
         for i, (name, a, b) in enumerate(rows)]
(OUT / "tornado.csv").write_text("y,input,low,high,base\n" + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} inputs written")
