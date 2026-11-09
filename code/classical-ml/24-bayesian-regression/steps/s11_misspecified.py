import numpy as np
from s05_predictive import NOISE, PRIOR_SD

Z90 = 1.6449


def curve(x):
    """The truth is now curved; the model is still a line."""
    return 0.5 + 0.1 * x + 0.25 * x**2


def basis(x, degree):
    return np.column_stack([x**k for k in range(degree + 1)])


def hold(n, degree, at=0.0, sets=2000):
    """At x = at, an end of the data: the share of fresh y inside the 90% interval, and the weights' half-width."""
    rng, hits, widths = np.random.default_rng(3), 0, []
    for _ in range(sets):
        x = rng.uniform(0, 4, n)
        y = curve(x) + rng.normal(0, NOISE, n)
        Phi = basis(x, degree)
        cov = np.linalg.inv(np.eye(degree + 1) / PRIOR_SD**2 + Phi.T @ Phi / NOISE**2)
        mean, phi = cov @ Phi.T @ y / NOISE**2, basis(np.array([at]), degree)[0]
        sd = np.sqrt(NOISE**2 + phi @ cov @ phi)
        hits += abs(curve(at) + rng.normal(0, NOISE) - phi @ mean) <= Z90 * sd
        widths.append(Z90 * np.sqrt(phi @ cov @ phi))
    return hits / sets, np.mean(widths)


if __name__ == "__main__":
    print("points   line: holds, weights' half-width   quadratic: holds, weights' half-width")
    for n in (5, 50, 500, 5000):
        (a, wa), (b, wb) = hold(n, 1), hold(n, 2)
        print(f"{n:6d}   {a:11.3f} {wa:20.3f}   {b:16.3f} {wb:20.3f}")
