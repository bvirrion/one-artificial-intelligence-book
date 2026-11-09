"""Test accuracy against AdamW's weight decay, mean and standard deviation over five seeds, from s11's output."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/deep-learning/11-optimisers"
text = (HERE / "outputs/s11_decay_sweep.txt").read_text(encoding="utf8")
with open(OUT / "decay.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["position", "decay", "mean", "std"])
    rows = re.findall(r"weight decay\s+([\d.]+)\s+mean ([\d.]+)\s+std ([\d.]+)", text)
    for k, (decay, mean, std) in enumerate(rows):
        w.writerow([k, decay, mean, std])
