import numpy as np

THETA, FLIP = 0.3, 0.2  # labels 1[x >= 0.3], each flipped with probability 0.2: no rule is perfect
GRID = np.linspace(0, 1, 1000)  # the class: 1000 thresholds


def true_errors():
    """Exact: a threshold t errs with probability 0.2 outside the band between t and 0.3, and 0.8 inside it."""
    return FLIP + (1 - 2 * FLIP) * np.abs(GRID - THETA)


def train_errors(m, rng):
    x = rng.random(m)
    y = (x >= THETA) ^ (rng.random(m) < FLIP)
    predictions = x[None, :] >= GRID[:, None]
    return np.mean(predictions != y[None, :], axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    delta, runs = 0.05, 2000
    L = true_errors()
    print(f"{len(GRID)} thresholds; the largest gap |training error - true error| over the class, {runs} runs")
    print("   m   95th percentile of the largest gap   bound sqrt(ln(2|H|/delta) / 2m)")
    for m in (100, 1000, 10000):
        gaps = [np.abs(train_errors(m, rng) - L).max() for _ in range(runs)]
        print(f"{m:5d}            {np.quantile(gaps, 1 - delta):.4f}                           "
              f"{np.sqrt(np.log(2 * len(GRID) / delta) / (2 * m)):.4f}")
