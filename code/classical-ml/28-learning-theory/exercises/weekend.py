"""Weekend problem: bound against reality. Tightest-fit learners for thresholds, intervals and rectangles;
measured sample need against the VC bound and the finite-class bound with 64-bit parameters."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s10_vc_bound import vc_bound  # noqa: E402

THETA, LO, HI = 0.3, (0.2, 0.3), (0.7, 0.8)  # threshold; interval [0.2, 0.6]; rectangle [0.2, 0.7] x [0.3, 0.8]


def threshold_errors(m, rng, runs):
    x = rng.random((runs, m))
    return np.where(x >= THETA, x, 1.0).min(1) - THETA


def interval_errors(m, rng, runs):
    x = rng.random((runs, m))
    pos = (x >= 0.2) & (x <= 0.6)
    width = np.where(pos, x, -np.inf).max(1) - np.where(pos, x, np.inf).min(1)
    return 0.4 - np.where(pos.any(1), width, 0.0)


def rectangle_errors(m, rng, runs):
    P = rng.random((runs, m, 2))
    pos = np.all((P >= LO) & (P <= HI), axis=2)
    side = [np.where(pos, P[:, :, k], -np.inf).max(1) - np.where(pos, P[:, :, k], np.inf).min(1) for k in (0, 1)]
    return 0.25 - np.where(pos.any(1), side[0] * side[1], 0.0)


CLASSES = {"thresholds": (threshold_errors, 1), "intervals": (interval_errors, 2), "rectangles": (rectangle_errors, 4)}


def measured_need(errors, eps, delta, runs=20000, seed=0):
    rng = np.random.default_rng(seed)
    m = 1
    while np.mean(errors(m, rng, runs) > eps) > delta:
        m += 1
    return m


def finite_bound(d, eps, delta):
    """Realisable finite-class bound with each of d parameters a 64-bit number: |H| <= 2^(64 d)."""
    return (64 * d * np.log(2) + np.log(1 / delta)) / eps


def solve(eps=0.1, delta=0.05):
    out = {}
    for name, (errors, d) in CLASSES.items():
        need = measured_need(errors, eps, delta)
        vc = vc_bound(d, eps, delta)
        out[name] = {"d": d, "need": need, "vc": float(vc), "finite": float(finite_bound(d, eps, delta)),
                     "looseness": float(vc / need)}
    return out


if __name__ == "__main__":
    for eps in (0.1, 0.05):
        for name, r in solve(eps).items():
            print(eps, name, r)
    rng = np.random.default_rng(1)
    print("mean errors at m = 50:", [round(float(f(50, rng, 20000).mean()), 4) for f, _ in CLASSES.values()])
