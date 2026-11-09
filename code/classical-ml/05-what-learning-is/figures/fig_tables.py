"""The error curve, the chosen degrees and the inflation table, from what the steps and the problem print."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from fortune import formula, table  # noqa: E402

OUT = ROOT / "figdata/classical-ml/05-what-learning-is"
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "curve.csv", "w") as f:
    f.write("degree,train,test\n")
    for row in (HERE / "outputs/s05_table.txt").read_text().splitlines()[2:]:
        f.write(",".join(row.split()) + "\n")
with open(OUT / "chosen.csv", "w") as f:
    f.write("degree,count\n")
    counts = dict(row.split() for row in (HERE / "outputs/s07_many.txt").read_text().splitlines()[2:])
    for degree in range(0, 16):
        f.write(f"{degree},{counts.get(str(degree), 0)}\n")
with open(OUT / "inflation.csv", "w") as f:
    f.write("n,M,inflation,formula\n")
    for n, m, inflation, _, _ in table():
        f.write(f"{n},{m},{inflation:.4f},{formula(m, n):.4f}\n")
for size in (100, 1000):
    with open(OUT / f"inflation{size}.csv", "w") as f:
        f.write("M,inflation,formula\n")
        for n, m, inflation, _, _ in table():
            if n == size:
                f.write(f"{m},{inflation:.4f},{formula(m, n):.4f}\n")
