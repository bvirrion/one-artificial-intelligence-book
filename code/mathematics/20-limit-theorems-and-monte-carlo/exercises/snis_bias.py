"""The bias of self-normalised importance sampling, against the delta-method prediction."""
import numpy as np


def run(n, rows, rng):
    x = rng.normal(0.0, 2.0, size=(rows, n))
    w = np.exp(-0.5 * x ** 2 + 0.5 * (x / 2) ** 2)
    est = (w * x ** 2).sum(axis=1) / w.sum(axis=1)
    return est.mean() - 1, est.std(ddof=1) / np.sqrt(rows)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for n, rows in ((10, 200_000), (30, 100_000), (100, 40_000)):
        bias, se = run(n, rows, rng)
        print(f"n = {n:>4}: bias {bias:.5f} +- {se:.5f}   times n {bias * n:.3f} +- {se * n:.3f}")
    big = rng.normal(0.0, 2.0, size=4_000_000)
    w = np.exp(-0.5 * big ** 2 + 0.5 * (big / 2) ** 2)
    w = w / w.mean()
    f = big ** 2
    prediction = (w ** 2 * (1 - f)).mean()
    print(f"delta method: bias times n tends to E_q[w^2 (mu - f)] = {prediction:.3f}")
