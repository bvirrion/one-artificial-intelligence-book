"""Convex means every chord lies above the curve: search for a chord that doesn't."""
import numpy as np


def chord_violation(f, low, high, dim=1, tries=100_000, seed=2):
    """Random a, b in a box and t in (0, 1); return the worst f(t a + (1 - t) b) - (t f(a) + (1 - t) f(b))."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(low, high, (tries, dim)), rng.uniform(low, high, (tries, dim))
    t = rng.uniform(0, 1, (tries, 1))
    gap = f(t * a + (1 - t) * b) - (t[:, 0] * f(a) + (1 - t[:, 0]) * f(b))
    worst = np.argmax(gap)
    return gap[worst], a[worst], b[worst], t[worst, 0]


if __name__ == "__main__":
    cases = (("x^2 / 4", lambda v: v[:, 0] ** 2 / 4, 1),
             ("x^2/4 + sin 3x", lambda v: v[:, 0] ** 2 / 4 + np.sin(3 * v[:, 0]), 1),
             ("|x|", lambda v: np.abs(v[:, 0]), 1),
             ("log(e^x + e^y)", lambda v: np.logaddexp(v[:, 0], v[:, 1]), 2),
             ("x y", lambda v: v[:, 0] * v[:, 1], 2))
    for name, f, dim in cases:
        gap, a, b, t = chord_violation(f, -4, 4, dim)
        if gap > 1e-12:
            print(f"{name:>15}: not convex: a = {np.round(a, 2)}, b = {np.round(b, 2)}, t = {t:.2f}, "
                  f"the curve is {gap:.3f} above the chord")
        else:
            print(f"{name:>15}: no chord below the curve in 100,000 tries (largest gap {gap:.1e})")
