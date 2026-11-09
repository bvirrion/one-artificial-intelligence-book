"""Weekend problem: the loaded die audit. Rolls into a loaded stretch until the filtered P(loaded) passes 0.9."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_casino import START, A, B  # noqa: E402


def drift():
    """Expected gain in log-odds of loaded against fair per roll from the loaded die: KL(loaded || fair)."""
    return float(np.sum(B[1] * np.log(B[1] / B[0])))


def filtered(x):
    """P(loaded at t | rolls up to t), by the scaled forward recursion."""
    a, out = START * B[:, x[0]], []
    a = a / a.sum()
    out.append(a[1])
    for f in x[1:]:
        a = (a @ A) * B[:, f]
        a = a / a.sum()
        out.append(a[1])
    return np.array(out)


def simulate(runs=2000, fair=200, loaded=200, level=0.9, seed=0):
    """Fair rolls, then a loaded stretch (held loaded, for the audit); the roll at which the filter passes level."""
    rng = np.random.default_rng(seed)
    hits, before = [], []
    for _ in range(runs):
        x = np.r_[rng.choice(6, fair, p=B[0]), rng.choice(6, loaded, p=B[1])]
        p = filtered(x)
        before.append(p[fair - 1])
        above = np.flatnonzero(p[fair:] > level)
        hits.append(above[0] + 1 if len(above) else np.nan)
    return np.array(hits), np.array(before)


def logit(p):
    return float(np.log(p / (1 - p)))


def main():
    k = drift()
    hits, before = simulate()
    start = float(np.median(before))
    predicted = (logit(0.9) - logit(start)) / k
    lasts = np.random.default_rng(1).geometric(A[1, 0], len(hits))  # stretch lengths under the casino's transitions
    caught = float(np.mean(hits <= lasts))
    return (round(k, 4), round(start, 3), round(float(predicted), 1), float(np.median(hits)),
            round(float(np.mean(hits)), 1), round(float(np.mean(hits <= 20)), 3), int(np.isnan(hits).sum()),
            round(caught, 3))


if __name__ == "__main__":
    print(main())
