"""Figure data for chapter 21: soft assignment, the bound and its gap, restarts, and the collapse against the floor."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s05_gmm import fit, groups, m_step  # noqa: E402
from s08_underflow import log_e_step  # noqa: E402
from s11_elbo import elbo  # noqa: E402

X, _ = groups()


def soft():
    (w, mu, cov), r, history = fit(X, 3, floor=1e-6)
    order = np.argsort(np.argsort(mu[:, 0]))  # name components by the order of their means along x
    label = order[r.argmax(1)]
    np.savetxt(OUT / "soft.csv", np.c_[X, label, r.max(1)], delimiter=",", header="x,y,label,top", comments="",
               fmt=["%.3f", "%.3f", "%d", "%.4f"])


def sawtooth():
    w, mu, cov = np.full(3, 1 / 3), X[[0, 1, 2]], np.array([np.eye(2)] * 3)
    q, ll = log_e_step(X, w, mu, cov)
    rows = [(0.0, ll, ll)]
    for t in range(1, 11):
        w, mu, cov = m_step(X, q)
        r, ll = log_e_step(X, w, mu, cov)
        rows.append((t - 0.5, ll, elbo(X, q, w, mu, cov)))  # after the M step: the bound with the old q
        q = r
        rows.append((t, ll, elbo(X, q, w, mu, cov)))  # after the E step: the gap closes
    np.savetxt(OUT / "sawtooth.csv", rows, delimiter=",", header="t,loglik,bound", comments="", fmt="%.4f")


def restarts():
    histories = [fit(X, 3, seed=seed, floor=1e-6)[2] for seed in range(50)]
    n = max(len(h) for h in histories)
    curves = np.array([h + [h[-1]] * (n - len(h)) for h in histories])  # held level after convergence
    np.savetxt(OUT / "restarts.csv", np.c_[np.arange(1, n + 1), curves.T], delimiter=",",
               header="t," + ",".join(f"s{s}" for s in range(50)), comments="", fmt="%.3f")


def collapse():
    Xs = np.r_[X, [[8.0, -3.0]]]
    start = (np.array([0.5, 0.3, 0.2]), np.array([[0.0, 0.0], [3.0, 3.0], [8.0, -3.0]]),
             np.array([np.eye(2), np.eye(2), 0.1 * np.eye(2)]))
    rows = []
    for floor in 10.0 ** -np.arange(1, 41, 3):
        on_point = fit(Xs, 3, start=start, floor=floor)[2][-1]
        rows.append((np.log10(floor), on_point))
    proper = fit(Xs, 3, seed=0, floor=1e-6)[2][-1]
    np.savetxt(OUT / "collapse.csv", [(a, b, proper) for a, b in rows], delimiter=",",
               header="log10floor,on_point,proper", comments="", fmt="%.3f")


if __name__ == "__main__":
    soft()
    sawtooth()
    restarts()
    collapse()
