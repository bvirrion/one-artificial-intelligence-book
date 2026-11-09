"""Exercise 6: a mixture on the first two standardised principal components of the bundled wine table."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from sklearn.datasets import load_wine  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402


def main():
    X, y = load_wine(return_X_y=True)
    Z = (X - X.mean(0)) / X.std(0)
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    P = Z @ Vt[:2].T  # the first two components, as in chapter 20
    bic = {k: round(float(GaussianMixture(k, n_init=5, random_state=0).fit(P).bic(P)), 1) for k in range(1, 7)}
    model = GaussianMixture(3, n_init=5, random_state=0).fit(P)
    return bic, round(float(adjusted_rand_score(y, model.predict(P))), 3)


if __name__ == "__main__":
    print(main())
