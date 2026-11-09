"""Figure data for chapter 22: a Viterbi trellis, posterior P(loaded) along the rolls, Baum-Welch from five starts."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s06_casino import sample  # noqa: E402
from s10_viterbi import posterior, viterbi  # noqa: E402
from s12_baum_welch import baum_welch  # noqa: E402

X, Z = sample(2000)


def trellis(n=12):
    """Twelve rolls around the first switch of the Viterbi path for all 2000 rolls."""
    path, _ = viterbi(X)
    first = int(np.flatnonzero(path[1:] != path[:-1])[0]) - 5
    w = slice(first, first + n)
    np.savetxt(OUT / "trellis.csv", np.c_[np.arange(first + 1, first + n + 1), X[w] + 1, path[w], Z[w]],
               delimiter=",", header="t,roll,path,true", comments="", fmt="%d")


def posterior_curve(n=400):
    gamma = posterior(X)[0]
    path, _ = viterbi(X)
    np.savetxt(OUT / "posterior.csv", np.c_[np.arange(1, n + 1), gamma[:n, 1], Z[:n], path[:n]], delimiter=",",
               header="t,loaded,true,viterbi", comments="", fmt=["%d", "%.4f", "%d", "%d"])


def starts(iters=300):
    x, _ = sample(5000, seed=1)
    rng = np.random.default_rng(0)  # the five starts of s14
    curves = []
    for _ in range(5):
        guess = np.array([0.5, 0.5]), rng.dirichlet([5, 5], 2), rng.dirichlet([5] * 6, 2)
        history = baum_welch(x, *guess, iters=iters)[1]
        curves.append(history + [history[-1]] * (iters - len(history)))  # held level after convergence
    np.savetxt(OUT / "starts.csv", np.c_[np.arange(1, iters + 1), np.array(curves).T], delimiter=",",
               header="t," + ",".join(f"s{i}" for i in range(5)), comments="", fmt="%.3f")


if __name__ == "__main__":
    trellis()
    posterior_curve()
    starts()
