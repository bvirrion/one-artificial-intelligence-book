"""Chart data for ch. 15 (s09): exposure against epsilon, seed 1. exposure.csv: sigma, eps, once
(rooms 1-10), many (rooms 11-20, planted 16 times), dedup (rooms 11-20 after deduplication),
control (rooms 21-30, never trained on)."""
import csv
from pathlib import Path

import _path  # noqa: F401
from project import SIGMAS, epsilon, scores, summary

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/15-project-the-privacy-utility-curve"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "exposure.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sigma", "eps", "once", "many", "dedup", "control"])
        for sigma in SIGMAS[1:]:
            r, d = summary(scores(sigma)), summary(scores(sigma, dedup=True))
            w.writerow([sigma, f"{epsilon(sigma):.4f}", f"{r['once']:.4f}", f"{r['16x']:.4f}",
                        f"{d['16x']:.4f}", f"{r['control']:.4f}"])


if __name__ == "__main__":
    main()
