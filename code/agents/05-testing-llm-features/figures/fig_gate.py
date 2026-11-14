"""Data for chapter 5's gate chart, simulated: how often two gates reject a change that costs 1, 3 or 5 points,
against the number of cases, at temperature 1 with one sample per case. The draws follow feature.py's knobs for
plain notes (old prompt wrong with chance 0.03; KEEP and HOT as printed), vectorised with NumPy; 2,000 runs a point.
Gate "detect" rejects when the paired interval lies wholly below 0; gate "bound" (s05) when its low end is below
-0.02."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from feature import HOT, KEEP, WRONG  # noqa: E402

SIZES, COSTS, RUNS, MARGIN, Z = (50, 100, 200, 400, 800, 1600, 3200), (0.01, 0.03, 0.05), 2000, 0.02, 1.959964


def wrong(rng, u, p, shape):
    """One reply per case at temperature 1: kept difficulty u with chance KEEP, else a fresh draw at p + HOT."""
    keep = rng.random(shape) < KEEP
    return np.where(keep, u < p, rng.random(shape) < p + HOT)


def rejects(n, cost, seed):
    rng = np.random.default_rng(seed)
    p = WRONG["v4"]["plain"]
    u = rng.random((RUNS, n))  # each case's difficulty, shared by the two prompts
    d = wrong(rng, u, p, u.shape).astype(float) - wrong(rng, u, p + cost, u.shape)  # new - old score
    mean, se = d.mean(axis=1), d.std(axis=1, ddof=1) / np.sqrt(n)
    return (mean + Z * se < 0).mean(), (mean - Z * se < -MARGIN).mean()


def main():
    rows = ["n," + ",".join(f"{g}{round(c * 100)}" for g in ("detect", "bound") for c in COSTS)]
    for n in SIZES:
        got = [rejects(n, c, seed=n * 100 + round(c * 100)) for c in COSTS]
        rows.append(f"{n}," + ",".join(f"{g[i]:.3f}" for i in (0, 1) for g in got))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
