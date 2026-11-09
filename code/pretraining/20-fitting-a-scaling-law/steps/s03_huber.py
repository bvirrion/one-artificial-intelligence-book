import itertools
import math

import numpy as np
from lab.scaling import fit_best, pool
from scipy.optimize import minimize
from scipy.special import huber, logsumexp

rows = pool()
P, D, L = (np.array([r[k] for r in rows], float) for k in ("parameters", "tokens_seen", "held_out"))
TARGET = (934_656, 2**22)


def objective(x, reduce):
    """Hoffmann and colleagues' equation 11: a Huber loss (delta 1e-3) between log-sum-exp of the three terms and
    log L, in a = log A, b = log B, e = log E and the two exponents."""
    a, b, e, alpha, beta = x
    pred = logsumexp([a - alpha * np.log(P), b - beta * np.log(D), np.full_like(P, e)], axis=0)
    return reduce(huber(1e-3, pred - np.log(L)))


def report(label, fit):
    a, b, e, alpha, beta = fit.x
    pred = np.exp(a) * P**-alpha + np.exp(b) * D**-beta + np.exp(e)
    at = np.exp(a) * TARGET[0] ** -alpha + np.exp(b) * TARGET[1] ** -beta + np.exp(e)
    rmse = np.sqrt(np.mean((pred - L) ** 2))
    print(f"{label:24s} {fit.nit:3d} iterations, objective {fit.fun:.1e}, success {fit.success}: "
          f"E {math.exp(e):.3f}, a {alpha:.3f}, b {beta:.3f}; rmse {rmse:.4f}; target {at:.3f}")


start = (math.log(406.4), math.log(410.7), math.log(1.69), 0.34, 0.28)  # the paper's own values
grid = list(itertools.product((0, 10, 20), (0, 10, 20), (-1, 0, 1), (0, 1, 2), (0, 1, 2)))  # 243 starts
for name, reduce in (("mean", np.mean), ("sum", np.sum)):
    report(f"L-BFGS-B, {name}, 1 start", minimize(objective, start, args=(reduce,), method="L-BFGS-B"))
    fits = [minimize(objective, s, args=(reduce,), method="L-BFGS-B") for s in grid]
    report(f"L-BFGS-B, {name}, 243", min(fits, key=lambda f: f.fun))
law = fit_best(rows)
print(f"{'lab: bounded, on L, 108':24s} {'':47s} E {law.params['E']:.3f}, a {law.params['a']:.3f}, "
      f"b {law.params['b']:.3f}; "
      f"rmse {law.rmse:.4f}; target {law.predict(*TARGET):.3f}")
