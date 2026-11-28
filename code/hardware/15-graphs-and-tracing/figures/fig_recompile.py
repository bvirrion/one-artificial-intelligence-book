"""Writes figdata/hardware/15-graphs-and-tracing/recompile.csv from s09's captured output: for
each length, the first call, the steady compiled call and eager, in ms, and whether that
length compiled a new graph. Reads the measured output; times nothing itself."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/15-graphs-and-tracing"
OUT.mkdir(parents=True, exist_ok=True)
rows, graphs = [], 0
for line in (HERE / "outputs/s09_recompile.txt").read_text(encoding="utf8").splitlines():
    m = re.match(r"T +(\d+): first call +([\d.]+) ms, then +([\d.]+) ms \(eager +([\d.]+)\);"
                 r" graphs so far (\d+)", line)
    if m:
        T, first, steady, eager, n = m.groups()
        rows.append(f"{T},{first},{steady},{eager},{int(int(n) > graphs)}")
        graphs = int(n)
(OUT / "recompile.csv").write_text("T,first,steady,eager,compiled\n" + "\n".join(rows) + "\n",
                                    encoding="utf8")
print(f"{len(rows)} lengths written")
