"""Writes figdata/hardware/20-project-a-tiny-tensor-compiler/times.csv from s11's captured
output: per graph, the milliseconds of a call each way and g++'s compile time.
Reads the measured output; times nothing itself."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/20-project-a-tiny-tensor-compiler"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s11_measure.txt").read_text(encoding="utf8")
rows = re.findall(r"^(\w+) +([\d.]+) +([\d.]+) +([\d.]+) +([\d.]+) +(\d+) ", text, flags=re.M)
lines = [f"{i},{name}," + ",".join(values) for i, (name, *values) in enumerate(rows)]
header = "x,graph,interpreter,numpy,tanh,exp,compile"
(OUT / "times.csv").write_text(header + "\n" + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} graphs written")
