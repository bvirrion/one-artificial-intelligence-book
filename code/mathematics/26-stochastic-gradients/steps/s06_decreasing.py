"""A decreasing rate: large steps first, then smaller ones that lower the floor."""
import numpy as np
from s01_full import best_loss, loss, make_data


def sgd_schedule(x, y, batch, rate_at, passes, seed=1, checkpoints=()):
    """Like s03's sgd, with rate_at(t) giving the rate of step t."""
    rng, n, t = np.random.default_rng(seed), len(y), 0
    w, record = np.zeros(x.shape[1]), {}
    for p in range(passes):
        order = rng.permutation(n)
        for start in range(0, n - batch + 1, batch):
            i = order[start:start + batch]
            w, t = w - rate_at(t) * 2 * x[i].T @ (x[i] @ w - y[i]) / batch, t + 1
        if p + 1 in checkpoints:
            record[p + 1] = loss(x, y, w)
    return w, record


if __name__ == "__main__":
    x, y = make_data()
    best = best_loss(x, y)
    steps_per_pass = len(y) // 32
    for name, rate_at in (("constant 0.1", lambda t: 0.1),
                          ("0.1 / (1 + t / 3125)", lambda t: 0.1 / (1 + t / steps_per_pass))):
        _, record = sgd_schedule(x, y, 32, rate_at, 16, checkpoints=(1, 2, 4, 8, 16))
        print(f"{name:>20}: excess after passes 1, 2, 4, 8, 16:",
              "  ".join(f"{record[p] - best:.1e}" for p in (1, 2, 4, 8, 16)))
