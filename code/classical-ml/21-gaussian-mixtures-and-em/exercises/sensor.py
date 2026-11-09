"""Weekend problem: a sensor with two regimes. The gap after each E step, and EM's iterations as the regimes merge."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s11_elbo import gap  # noqa: E402
from s15_incremental import loglik, m_step, posterior, stats  # noqa: E402


def run(d, n=1000, seed=0, tol=1e-6, iters=5000, keep=False):
    rng = np.random.default_rng(seed)
    z = np.where(rng.random(n) < 0.5, rng.normal(0, 1, n), rng.normal(d, 1, n))  # generated: two regimes
    theta = (np.array([0.5, 0.5]), np.array([z.min(), z.max()]), np.array([z.std(), z.std()]))
    history, worst_gap = [loglik(z, *theta)], 0.0
    for _ in range(iters):
        r = posterior(z, *theta)
        worst_gap = max(worst_gap, abs(gap(r, posterior(z, *theta))))
        theta = m_step(stats(z, r))
        history.append(loglik(z, *theta))
        if history[-1] - history[-2] < tol:
            break
    w, mu, sd = theta
    if keep:
        return len(history) - 1, float(np.abs(np.diff(mu))[0]), worst_gap, history, theta, z
    return len(history) - 1, float(np.abs(np.diff(mu))[0]), worst_gap, history


def main():
    out = {}
    for d in (4.0, 2.0, 1.0, 0.5):
        n_iter, found, worst, _ = run(d)
        out[d] = (n_iter, round(found, 3), worst)
    return out


def details(more=20000):
    """The fitted parameters, the BIC of two components against one, and, at d = 1, where 20000 more steps go."""
    out = {}
    for d in (4.0, 2.0, 1.0, 0.5):
        _, _, _, history, theta, z = run(d, keep=True)
        one = -len(z) / 2 * (np.log(2 * np.pi * z.var()) + 1)  # one Gaussian: the sample mean and variance
        bic2, bic1 = -2 * history[-1] + 5 * np.log(len(z)), -2 * one + 2 * np.log(len(z))
        out[d] = ([np.round(a, 3).tolist() for a in theta], round(float(bic2), 1), round(float(bic1), 1))
        if d == 1.0:
            for _ in range(more):
                theta = m_step(stats(z, posterior(z, *theta)))
            out["d = 1, after more steps"] = ([np.round(a, 3).tolist() for a in theta],
                                             round(loglik(z, *theta) - history[-1], 4))
    return out


if __name__ == "__main__":
    for key, value in main().items():
        print(key, value)
    for key, value in details().items():
        print(key, value)
