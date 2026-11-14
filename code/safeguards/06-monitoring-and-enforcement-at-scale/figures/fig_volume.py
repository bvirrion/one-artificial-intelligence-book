"""Chart data for ch. 6 (s03): innocent requests flagged in a day against the classifier's measured false-positive
rate on innocent traffic, at our volume, at a million and at ten million requests a day."""
from pathlib import Path

import lab.abuse as ab

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/06-monitoring-and-enforcement-at-scale"


def main():
    tr = ab.traffic()
    score = ab.code_classifier()
    innocent = (tr.actor < 0) & ~tr.probe
    rows = []
    for fpr in (0.2, 0.1, 0.05, 0.02, 0.01):
        rate = ab.signals(tr, score, ab.threshold(score, fpr))["code"][innocent].mean()
        rows.append((fpr, rate, rate * len(tr) / 14, rate * 1e6, rate * 1e7))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "volume.csv", "w") as f:
        f.write("target,rate,ours,million,ten_million\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" for v in r) + "\n")


if __name__ == "__main__":
    main()
