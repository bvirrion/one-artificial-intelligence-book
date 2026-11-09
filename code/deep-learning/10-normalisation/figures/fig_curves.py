"""Test accuracy by epoch at depth 30, from the captured output of s01."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/deep-learning/10-normalisation"
text = (HERE / "outputs/s01_deep_bn.txt").read_text(encoding="utf8")
runs = re.split(r"^lr ", text, flags=re.M)[1:]
columns = {}
for run in runs:
    head = run.splitlines()[0]
    key = ("plain" if "without" in head else "bn") + ("01" if head.startswith("0.1") else "002")
    columns[key] = re.findall(r"test accuracy ([\d.]+)", run)
with open(OUT / "curves.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", *columns])
    for epoch in range(5):
        w.writerow([epoch + 1, *(columns[k][epoch] for k in columns)])
