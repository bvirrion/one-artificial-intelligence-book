"""Log SNR against the step for the copied, rescaled and SNR-0.01 schedules at T = 100."""
import csv

from _common import OUT
from s05_planted import SCHEDULES

names = {"copied": "copied, used at 100", "rescaled": "rescaled to 100",
         "mutant": "rescaled, terminal SNR 0.01"}
with open(OUT / "snr.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["k", *names])
    for k in range(1, 101):
        w.writerow([k, *(f"{float(SCHEDULES[n].snr()[k].log()):.4f}" for n in names.values())])
print("written")
