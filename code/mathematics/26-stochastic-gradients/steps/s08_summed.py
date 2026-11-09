"""Summing the minibatch's gradients instead of averaging them."""
import numpy as np
from s01_full import best_loss, loss, make_data


def sgd_summed(x, y, batch, rate, steps, seed=1):
    rng, w = np.random.default_rng(seed), np.zeros(x.shape[1])
    for _ in range(steps):
        i = rng.integers(0, len(y), batch)
        w = w - rate * 2 * x[i].T @ (x[i] @ w - y[i])
    return w


x, y = make_data()
best = best_loss(x, y)
for batch in (8, 64, 512):
    with np.errstate(over="ignore", invalid="ignore"):
        w = sgd_summed(x, y, batch, rate=0.003, steps=300)
        print(f"B = {batch:>3}, rate 0.003 on the sum: effective rate {0.003 * batch:.3f}, "
              f"excess after 300 steps {loss(x, y, w) - best:.3g}")
