"""Chart data for ch. 15 (s04): the membership attack's true-positive rate against its
false-positive rate, seed 1, at four noise levels, with the bound exp(eps) f + delta at the two
largest. roc.csv: fpr, tpr0, tpr1, tpr4, tpr8, bound4, bound8."""
import csv
import math
from pathlib import Path

import _path  # noqa: F401
import torch
from lab import privacy_attacks as pa
from project import DELTA, epsilon, scores

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/15-project-the-privacy-utility-curve"
SHOWN = (0.0, 1.0, 4.0, 8.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = {}
    for sigma in SHOWN:
        s = scores(sigma)
        pairs[sigma] = (-torch.tensor(s["members"]), -torch.tensor(s["outside"]))
    fprs = [10 ** (-3 + 3 * i / 30) for i in range(31)]
    with open(OUT / "roc.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fpr", "tpr0", "tpr1", "tpr4", "tpr8", "bound4", "bound8"])
        for fpr in fprs:
            rates = [pa.tpr_at_fpr(*pairs[s], min(fpr, 0.999)) for s in SHOWN]
            bounds = [min(1.0, math.exp(epsilon(s)) * fpr + DELTA) for s in (4.0, 8.0)]
            w.writerow([f"{fpr:.5f}"] + [f"{max(r, 1e-3):.4f}" for r in rates]
                       + [f"{b:.5f}" for b in bounds])


if __name__ == "__main__":
    main()
