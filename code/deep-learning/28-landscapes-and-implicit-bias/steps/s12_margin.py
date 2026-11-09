import math

import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(0)
points = rng.normal(size=(200, 2)) + np.array([1.0, 0.5])
labels = np.where(rng.random(200) < 0.5, 1.0, -1.0)
points *= labels[:, None]  # two clouds, opposite sides of the origin
keep = labels * (points @ np.array([1.0, 0.5])) > 0.4  # a gap: linearly separable
points, labels = points[keep][:40], labels[keep][:40]
signed = labels[:, None] * points  # each row y_i x_i; the model is sign(w . x), no bias


def svm():
    """The hard-margin direction: min |w|^2 / 2 subject to y_i w . x_i >= 1."""
    rule = {"type": "ineq", "fun": lambda w: signed @ w - 1, "jac": lambda w: signed}
    return minimize(lambda w: w @ w / 2, np.ones(2), jac=lambda w: w, constraints=[rule]).x


def descend(checks, lr=1.0):
    """Gradient descent on the mean logistic loss from w = 0; w at each step in checks."""
    w, seen = np.zeros(2), {}
    for t in range(1, max(checks) + 1):
        margins = signed @ w
        w = w + lr * signed.T @ (0.5 - 0.5 * np.tanh(margins / 2)) / len(signed)
        if t in checks:
            seen[t] = w.copy()
    return seen


if __name__ == "__main__":
    best = svm()
    print(f"{len(points)} points; max-margin direction {best / np.linalg.norm(best)}")
    print("steps t     |w|   angle to it, degrees   angle * ln t")
    for t, w in descend({10 ** k for k in range(1, 7)}).items():
        cos = w @ best / (np.linalg.norm(w) * np.linalg.norm(best))
        angle = math.degrees(math.acos(min(1.0, cos)))
        print(f"{t:9,d}{np.linalg.norm(w):8.2f}{angle:23.4f}{angle * math.log(t):15.3f}")
