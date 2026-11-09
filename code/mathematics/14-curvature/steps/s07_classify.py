"""Minimum, maximum or saddle, from the signs of the eigenvalues; and where the test says nothing."""
import numpy as np


def classify(H):
    values = np.linalg.eigvalsh(H)
    if (values > 0).all():
        return values, "minimum"
    if (values < 0).all():
        return values, "maximum"
    if (values > 0).any() and (values < 0).any():
        return values, "saddle"
    return values, "the test says nothing"


CASES = (("x^2 + 2 y^2", [[2, 0], [0, 4]]), ("-x^2 - 2 y^2", [[-2, 0], [0, -4]]), ("x^2 - 2 y^2", [[2, 0], [0, -4]]),
         ("x y", [[0, 1], [1, 0]]), ("x^4 + y^4", [[0, 0], [0, 0]]), ("-x^4 - y^4", [[0, 0], [0, 0]]),
         ("x^3 + y^3", [[0, 0], [0, 0]]))
for name, H in CASES:
    values, verdict = classify(np.array(H, dtype=float))
    print(f"{name:>13} at 0: eigenvalues {values}: {verdict}")
