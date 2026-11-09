"""The dual function of s07's problem with one constraint: concave, below the primal, and equal at its top."""
import numpy as np


def minimiser(mu):
    """Of the Lagrangian (x - 2)^2 + (y - 1)^2 + mu (x + y - 2), in closed form."""
    return np.array([2 - mu / 2, 1 - mu / 2])


def dual(mu):
    v = minimiser(mu)
    return (v[0] - 2) ** 2 + (v[1] - 1) ** 2 + mu * (v.sum() - 2)


if __name__ == "__main__":
    grid = np.linspace(0, 3, 301)
    values = np.array([dual(mu) for mu in grid])
    print(f"primal optimum 0.5 at (1.5, 0.5); dual: largest {values.max():.4f} at mu = {grid[np.argmax(values)]:.2f}; "
          f"above 0.5 anywhere: {bool(np.any(values > 0.5 + 1e-12))}")
    print(f"second differences of the dual all <= 0 (concave): {bool(np.all(np.diff(values, 2) <= 1e-12))}")
    mu = 0.0
    for step in range(1, 41):
        mu = max(0.0, mu + 0.5 * (minimiser(mu).sum() - 2))
        if step in (1, 2, 5, 10, 40):
            print(f"dual ascent step {step:>2}: mu = {mu:.6f}, point {np.round(minimiser(mu), 6)}, dual {dual(mu):.6f}")
