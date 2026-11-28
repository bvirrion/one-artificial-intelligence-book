"""Writes figdata/hardware/25-chip-design-for-ml-engineers/area.csv from s06's captured output:
the gates of the array multiplier at each width, with 6 n^2 beside them. Counted; reads only."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/25-chip-design-for-ml-engineers"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s06_area.txt").read_text(encoding="utf8")
rows = [(int(n), int(g)) for n, g in re.findall(r"^ *(\d+) bits: +(\d+) gates", text, re.M)]
lines = [f"{n},{g},{6 * n * n}" for n, g in rows]
(OUT / "area.csv").write_text("width,gates,square\n" + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} widths written")
