"""Test accuracy against batch size, mean of two seeds, from the captured output of s10."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/deep-learning/10-normalisation"
text = (HERE / "outputs/s10_sweep.txt").read_text(encoding="utf8")
with open(OUT / "sweep.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["batch", "batchnorm", "layernorm", "groupnorm"])
    for size, rest in re.findall(r"^batch\s+(\d+)\s+(.*)$", text, re.M):
        pairs = re.findall(r"(\w+) ([\d.]+) ([\d.]+)", rest)
        w.writerow([size, *(f"{(float(a) + float(b)) / 2:.4f}" for _, a, b in pairs)])
