"""Exercise 4: the weight (1 - a) / b restores the sum of the rest when b is a share of ALL rows (Algorithm 2)."""
import numpy as np


def main(a=0.2, b=0.1, draws=4000):
    rng = np.random.default_rng(0)
    g = rng.standard_t(3, 10000)  # generated gradients with heavy tails
    n = len(g)
    order = np.argsort(-np.abs(g))
    rest = order[int(a * n):]
    target = g[rest].sum()
    as_algorithm, as_text = [], []
    for _ in range(draws):
        drawn = rng.choice(rest, int(b * n), replace=False)  # Algorithm 2: b times all rows
        as_algorithm.append(g[drawn].sum() * (1 - a) / b)
        drawn = rng.choice(rest, int(b * len(rest)), replace=False)  # the text: b times the rest
        as_text.append(g[drawn].sum() * (1 - a) / b)
    error = np.std(as_algorithm) / np.sqrt(draws)  # standard error of the mean over the draws
    return (float(target), float(np.mean(as_algorithm)), float(error), float(np.mean(as_text)),
            float(np.mean(as_text) / target))


if __name__ == "__main__":
    print(main())
