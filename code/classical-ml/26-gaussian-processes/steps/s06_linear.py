import numpy as np
from s05_noise import condition

S, NOISE = 1.0, 0.5  # chapter 24: prior sd of each weight, noise sd


def linear(a, b):
    """The kernel of y = w0 + w1 x with w ~ N(0, S^2 I): S^2 (1 + a b)."""
    return S**2 * (1 + np.multiply.outer(a, b))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 4, 5)
    y = 1 + 0.2 * x + NOISE * rng.normal(size=5)  # chapter 24's line, noise and five points
    at = np.array([2.0, 10.0])
    mean, cov = condition(x, y, at, linear, noise=NOISE, jitter=0.0)
    Phi = np.column_stack([np.ones(5), x])  # chapter 24's posterior, in weight space
    Sw = np.linalg.inv(np.eye(2) / S**2 + Phi.T @ Phi / NOISE**2)
    mw = Sw @ Phi.T @ y / NOISE**2
    P = np.column_stack([np.ones(2), at])
    print(f"function space: mean {np.round(mean, 6)}, sd {np.round(np.sqrt(np.diag(cov)), 6)}")
    print(f"weight space  : mean {np.round(P @ mw, 6)}, sd {np.round(np.sqrt(np.diag(P @ Sw @ P.T)), 6)}")
    print(f"largest difference {max(np.abs(mean - P @ mw).max(), np.abs(cov - P @ Sw @ P.T).max()):.1e}")
