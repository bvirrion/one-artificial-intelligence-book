"""Chart data for ch. 12 (s09): federated averaging over 20 clients, test accuracy after each of 50 rounds.
fedavg.csv: round, same, skewed (s09's settings: ten local steps a round, learning rate 0.1)."""
import csv
from pathlib import Path

import _path  # noqa: F401
from digits import accuracy, clients, net
from lab.dp import fedavg

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/12-differential-privacy-and-federated-learning"


def curve(kind, local_steps, lr):
    out = []
    fedavg(net(), clients(kind), rounds=50, local_steps=local_steps, lr=lr, seed=0,
           on_round=lambda r, model: out.append(accuracy(model)))
    return out


def main():
    same, skewed = curve("same", 10, 0.1), curve("skewed", 10, 0.1)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "fedavg.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "same", "skewed"])
        for r in range(50):
            w.writerow([r + 1, f"{same[r]:.4f}", f"{skewed[r]:.4f}"])


if __name__ == "__main__":
    main()
