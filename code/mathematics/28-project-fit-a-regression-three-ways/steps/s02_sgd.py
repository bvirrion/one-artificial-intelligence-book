"""The third fitter: stochastic gradient descent on the mean squared error."""
import numpy as np


def fit_sgd(x, y, rate, epochs, batch=8, seed=0, record=None):
    """Shuffled minibatches; if record is a list, append the coefficients after every epoch."""
    rng, n = np.random.default_rng(seed), len(y)
    b = np.zeros(x.shape[1])
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch):
                i = order[start:start + batch]
                b = b - rate * 2 * x[i].T @ (x[i] @ b - y[i]) / len(i)
            if record is not None:
                record.append(b.copy())
    return b
