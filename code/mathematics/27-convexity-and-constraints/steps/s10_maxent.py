"""The most uncertain distribution on 1..6 with a given mean: the Lagrangian says p_i is proportional to exp(beta i)."""
import numpy as np
from scipy.optimize import brentq, minimize

FACES = np.arange(1, 7)


def exponential_form(beta):
    weights = np.exp(beta * FACES)
    return weights / weights.sum()


def max_entropy(mean):
    """Choose beta so that the exponential form has the required mean."""
    beta = brentq(lambda b: exponential_form(b) @ FACES - mean, -20, 20)
    return beta, exponential_form(beta)


def entropy(p):
    return -np.sum(p * np.log(np.maximum(p, 1e-300)))


if __name__ == "__main__":
    beta, p = max_entropy(4.5)
    print(f"mean 4.5: beta = {beta:.4f}, p = {np.round(p, 4)}, entropy {entropy(p):.4f} nats")
    result = minimize(lambda q: -entropy(q), np.full(6, 1 / 6), bounds=[(0, 1)] * 6, options={"ftol": 1e-14},
                      constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1},
                                   {"type": "eq", "fun": lambda q: q @ FACES - 4.5}])
    print(f"scipy, no formula:  p = {np.round(result.x, 4)}, entropy {-result.fun:.4f} nats")
    other = np.array([0, 0, 0.25, 0.25, 0.25, 0.25])
    print(f"uniform on 3..6, mean {other @ FACES:.1f}: entropy {entropy(other):.4f} nats")
