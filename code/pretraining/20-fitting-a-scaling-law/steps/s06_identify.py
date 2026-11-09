import numpy as np
from lab.scaling import bootstrap_law, fit_best, pool
from scipy.optimize import least_squares

rows = pool()
TARGET = (934_656, 2**22)
P, D, L = (np.array([r[k] for r in rows], float) for k in ("parameters", "tokens_seen", "held_out"))


def profile(E):
    """The best fit of the floor form with E held fixed: the other four refitted from several starts."""
    def residuals(x):
        return E + np.exp(x[0]) * P ** -x[1] + np.exp(x[2]) * D ** -x[3] - L
    starts = [(la, a, lb, b) for la in (2.0, 8.0) for a in (0.1, 0.5, 1.0)
              for lb in (2.0, 8.0) for b in (0.1, 0.5, 1.0)]
    fits = [least_squares(residuals, s, bounds=((-20, 0, -20, 0), (40, 2, 40, 2))) for s in starts]
    x = min(fits, key=lambda f: f.cost).x
    pred = E + np.exp(x[0]) * TARGET[0] ** -x[1] + np.exp(x[2]) * TARGET[1] ** -x[3]
    return np.sqrt(np.mean(residuals(x) ** 2)), x[1], x[3], pred


print(f"{'E':>5s}{'rmse':>8s}{'a':>8s}{'b':>8s}{'target':>8s}")
for E in (0.0, 0.5, 1.0, 1.5, 2.0, 2.2, 2.4, 2.6, 2.7):
    rmse, a, b, pred = profile(E)
    print(f"{E:5.1f}{rmse:8.4f}{a:8.3f}{b:8.3f}{pred:8.3f}")
samples = bootstrap_law(rows, n=1000, seed=0)
E, a, b = samples.param("E"), samples.param("a"), samples.param("b")
print(f"across the resamples: corr(E, a) {np.corrcoef(E, a)[0, 1]:+.2f}, corr(E, b) {np.corrcoef(E, b)[0, 1]:+.2f}, "
      f"corr(a, b) {np.corrcoef(a, b)[0, 1]:+.2f}; the full fit's rmse {fit_best(rows).rmse:.4f}")
