"""Chart data, read from the steps' outputs: 3-SAT against the clause ratio, and pigeonhole decisions."""
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = (HERE / "outputs" / "s05_random3sat.txt").read_text(encoding="utf8").splitlines()[2:]
with open(OUT / "sat.csv", "w", encoding="utf8") as f:
    f.write("ratio,fraction,median\n")
    for row in rows:
        f.write(",".join(row.split()) + "\n")
rows = (HERE / "outputs" / "s06_pigeonhole.txt").read_text(encoding="utf8").splitlines()[2:]
with open(OUT / "pigeon.csv", "w", encoding="utf8") as f:
    f.write("holes,decisions,factorial\n")
    for row in rows:
        holes, _, _, decisions = row.split()
        f.write(f"{holes},{decisions},{math.factorial(int(holes))}\n")
