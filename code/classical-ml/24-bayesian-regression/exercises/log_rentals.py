"""Exercise 4: the rentals on a log scale, where the planted noise is closer to constant; coverage by third."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s13_rentals import make_rentals  # noqa: E402


def held(X, y, train, test, transform, inverse):
    t = transform(y)
    w = np.linalg.lstsq(X[train], t[train], rcond=None)[0]
    sigma = np.sqrt(np.sum((t[train] - X[train] @ w) ** 2) / (len(train) - X.shape[1]))
    lo, hi = inverse(X[test] @ w - 1.6449 * sigma), inverse(X[test] @ w + 1.6449 * sigma)
    inside = (y[test] >= lo) & (y[test] <= hi)
    third = np.argsort(np.argsort(X[test] @ w)) * 3 // len(test)
    return round(float(inside.mean()), 3), tuple(round(float(inside[third == k].mean()), 3) for k in range(3))


def main():
    X, y, train, test = make_rentals()
    return {"count": held(X, y, train, test, lambda v: v, lambda v: v),
            "log": held(X, y, train, test, np.log1p, np.expm1), "zeros": int((y == 0).sum())}


if __name__ == "__main__":
    print(main())
