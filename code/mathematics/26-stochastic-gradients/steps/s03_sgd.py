"""Stochastic gradient descent: a step for every minibatch of B examples."""
import numpy as np
from s01_full import best_loss, loss, make_data


def sgd(x, y, batch, rate, passes, seed=1, checkpoints=(), shuffle=True):
    """Shuffle each pass and step on each minibatch's mean gradient. Return w and the loss at each checkpoint."""
    rng, n = np.random.default_rng(seed), len(y)
    w, seen, record = np.zeros(x.shape[1]), 0, {}
    marks = sorted(round(c * n) for c in checkpoints)
    while seen < passes * n:
        order = rng.permutation(n) if shuffle else np.arange(n)
        for start in range(0, n - batch + 1, batch):
            while marks and seen >= marks[0]:
                record[marks.pop(0) / n] = loss(x, y, w)
            if seen >= passes * n:
                break
            i = order[start:start + batch]
            w = w - rate * 2 * x[i].T @ (x[i] @ w - y[i]) / batch
            seen += batch
    while marks:
        record[marks.pop(0) / n] = loss(x, y, w)
    return w, record


if __name__ == "__main__":
    x, y = make_data()
    best = best_loss(x, y)
    _, record = sgd(x, y, batch=32, rate=0.1, passes=1, checkpoints=(0.01, 0.02, 0.05, 0.1, 0.5, 1))
    for p, value in record.items():
        steps = -(-round(p * len(y)) // 32)
        print(f"B = 32, rate 0.1, after {p:>4} of a pass ({steps:>4} steps): excess {value - best:.2e}")
