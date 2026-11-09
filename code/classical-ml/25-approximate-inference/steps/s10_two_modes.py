import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

CENTRES, SPREAD = np.array([[-3.0, 0.0], [3.0, 0.0]]), 0.6  # a planted target: two equal, well separated bumps
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(60)
Z0, Z1 = np.meshgrid(NODES, NODES)
GRID_W = np.outer(WEIGHTS, WEIGHTS) / WEIGHTS.sum() ** 2


def log_target(a, b):
    """log of 0.5 N(c1, 0.36 I) + 0.5 N(c2, 0.36 I): normalised, so its log evidence is 0."""
    bumps = [-((a - c[0]) ** 2 + (b - c[1]) ** 2) / (2 * SPREAD**2) for c in CENTRES]
    return logsumexp(np.stack(bumps), axis=0) - np.log(2) - np.log(2 * np.pi * SPREAD**2)


def elbo(v):
    m0, m1, s0, s1 = v[0], v[1], np.exp(v[2]), np.exp(v[3])
    return (log_target(m0 + s0 * Z0, m1 + s1 * Z1) * GRID_W).sum() + np.log(2 * np.pi * np.e * s0 * s1)


def chain(step, n, start, seed=0):
    rng = np.random.default_rng(seed)
    w, lp, out = np.array(start), log_target(*start), np.empty((n, 2))
    for t in range(n):
        proposal = w + step * rng.normal(size=2)
        lq = log_target(*proposal)
        if np.log(rng.random()) < lq - lp:
            w, lp = proposal, lq
        out[t] = w
    return out


if __name__ == "__main__":
    print("truth: half the mass on each side; mean of the first coordinate 0, sd 3.06")
    for start in ((1.0, 0.5), (-1.0, 0.5)):
        r = minimize(lambda v: -elbo(v), np.array([*start, 0.0, 0.0]), method="L-BFGS-B")
        print(f"VI from {start}: mean {np.round(r.x[:2], 3) + 0.0}, sd {np.round(np.exp(r.x[2:]), 3)},"
              f" ELBO {-r.fun:.4f} (log 2 = {np.log(2):.4f})")
    c = chain(0.6, 20000, (1.0, 0.0))
    print(f"chain of 20000 from (1, 0): share on the right {(c[:, 0] > 0).mean():.3f}, mean of the first"
          f" coordinate {c[:, 0].mean():.3f}, sd {c[:, 0].std():.3f}")
