"""Two features that move together: scaling each column does not help, rotating does."""
import numpy as np
from s06_least_squares import run


def correlated(n=500, rho=0.99, noise=0.1, seed=9):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = rho * a + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
    x = np.column_stack([a, b])
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    return x, x @ np.array([1.0, 1.0]) + noise * rng.normal(size=n)


if __name__ == "__main__":
    x, y = correlated()
    curvatures, steps, _ = run(x, y, 20_000)
    print(f"scaled columns:  k = {curvatures[-1] / curvatures[0]:7.2f}   converged in {steps} steps")
    values, vectors = np.linalg.eigh(x.T @ x / len(y))
    white = x @ vectors / np.sqrt(values)
    curvatures, steps, _ = run(white, y, 20_000)
    print(f"whitened:        k = {curvatures[-1] / curvatures[0]:7.2f}   converged in {steps} steps")
