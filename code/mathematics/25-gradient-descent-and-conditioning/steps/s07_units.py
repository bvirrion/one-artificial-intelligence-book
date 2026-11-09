"""Height in metres, mass in grams, and an intercept: the same model, badly scaled."""
import numpy as np
from s06_least_squares import least_squares


def people(n=200, seed=7):
    rng = np.random.default_rng(seed)
    height = rng.normal(1.70, 0.10, n)
    mass = rng.normal(70_000.0, 10_000.0, n)
    y = 20.0 + 30.0 * height + 0.001 * mass + rng.normal(0, 1.0, n)
    return np.column_stack([np.ones(n), height, mass]), y


if __name__ == "__main__":
    x, y = people()
    loss, grad, hessian = least_squares(x, y)
    curvatures = np.linalg.eigvalsh(hessian)
    print(f"curvatures {curvatures}   k = {curvatures[-1] / curvatures[0]:.3g}")
    w = np.zeros(3)
    for t in range(20_001):
        if t in (0, 1, 10, 100, 1_000, 10_000, 20_000):
            print(f"step {t:>6}: loss {loss(w):10.4f}   w = {np.round(w, 4)}")
        w = w - grad(w) / curvatures[-1]
    w_best = np.linalg.lstsq(x, y, rcond=None)[0]
    print(f"best: loss {loss(w_best):.4f}   w = {np.round(w_best, 4)}")
