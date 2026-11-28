"""Writes figdata/hardware/23-linux-for-accelerators/pinning.csv from s09's captured output: the
median of each case with its 10th and 90th percentiles. Measured on the laptop; reads only."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/23-linux-for-accelerators"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s09_unpinned.txt").read_text(encoding="utf8")
rows = re.findall(r"^(.+?), (\w+) +([\d.]+) ms \[([\d.]+), ([\d.]+)\]", text, flags=re.M)
lines = [f"{i},{m},{float(m) - float(lo):.2f},{float(hi) - float(m):.2f}"
         for i, (_, _, m, lo, hi) in enumerate(rows)]
header = "x,median,minus,plus\n"
(OUT / "pinning.csv").write_text(header + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} cases written")
