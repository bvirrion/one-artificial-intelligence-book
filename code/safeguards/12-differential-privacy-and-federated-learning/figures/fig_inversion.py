"""Chart data for ch. 12 (s10): a training digit and what one client's first-layer update gives back.
inversion.csv: row, col, digit, exact (one digit, no protection), noisy (clip 0.05, noise 1), batch (16 digits),
each clipped to [0, 1] for drawing (the reconstruction under noise goes far outside it)."""
import csv
from pathlib import Path

import _path  # noqa: F401
from digits import TRAIN, X, Y, invert, net
from lab.dp import fedavg

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/12-differential-privacy-and-federated-learning"


def guess(clip, sigma, n):
    start = net()
    before = {k: v.clone() for k, v in start.state_dict().items()}
    model = fedavg(start, [(X[TRAIN[:n]], Y[TRAIN[:n]])], rounds=1, local_steps=1, lr=0.1, seed=0, batch=n,
                   clip=clip, sigma=sigma)
    return invert(model.state_dict()["0.weight"] - before["0.weight"],
                  model.state_dict()["0.bias"] - before["0.bias"]).clamp(0, 1)


def main():
    panels = [X[TRAIN[0]], guess(None, 0.0, 1), guess(0.05, 1.0, 1), guess(None, 0.0, 16)]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "inversion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "col", "digit", "exact", "noisy", "batch"])
        for i in range(64):
            w.writerow([i // 8, i % 8] + [f"{float(p[i]):.4f}" for p in panels])


if __name__ == "__main__":
    main()
