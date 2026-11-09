"""Exercise 5: the BIC of s13 for 2 and 4 components, from the log-likelihood and the parameter count."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from sklearn.mixture import GaussianMixture  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    X = np.r_[rng.uniform([0, 0], [8, 1], (300, 2)), rng.uniform([0, 3], [8, 4], (300, 2))]
    out = {}
    for k in (2, 4):
        model = GaussianMixture(k, n_init=5, random_state=0).fit(X)
        p = k * 3 + k * 2 + k - 1
        ll = model.score(X) * len(X)
        out[k] = (p, round(float(ll), 1), round(float(-2 * ll + p * np.log(len(X))), 1), round(float(model.bic(X)), 1))
    return out


if __name__ == "__main__":
    print(main())
