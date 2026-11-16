"""log SNR of the linear and cosine schedules (s03), every fifth step."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s03_snr import SCHEDULES, snr  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
lin, cos = (snr(ab).log() for ab in SCHEDULES.values())
with open(OUT / "snr.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "linear", "cosine"])
    for k in [1, *range(5, 1001, 5)]:
        w.writerow([k, f"{lin[k - 1]:.4f}", f"{cos[k - 1]:.4f}"])
print("rows:", 201)
