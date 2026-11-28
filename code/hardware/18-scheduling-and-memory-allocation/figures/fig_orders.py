"""Writes figdata/hardware/18-scheduling-and-memory-allocation/orders.csv from s02's captured
output: the live KiB while each operation runs, for the order as traced and branch by branch."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/18-scheduling-and-memory-allocation"
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s02_two_orders.txt").read_text(encoding="utf8")
traced, branch = ([int(v) for v in line.split()] for line in re.findall(r"live KiB: (.*)", text))
rows = [f"{i + 1},{a},{b}" for i, (a, b) in enumerate(zip(traced, branch, strict=True))]
(OUT / "orders.csv").write_text("step,traced,branch\n" + "\n".join(rows) + "\n", encoding="utf8")
print(f"{len(rows)} operations written")
