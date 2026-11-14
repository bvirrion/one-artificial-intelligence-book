"""Exercise 2: the pocket variant keeps the best weights seen so far, here with the examples
drawn in a seeded random order; a search over a grid of lines finds the most any threshold unit gets."""
import itertools

import numpy as np
from common import step

s = step("s03_xor.py")
X, XOR, predict = s["X"], s["XOR"], s["predict"]


def right(w, b):
    return sum(predict(w, b, x) == t for x, t in zip(X, XOR, strict=True))


rng = np.random.default_rng(0)
w, b, best = np.zeros(2), 0.0, (right(np.zeros(2), 0.0), (np.zeros(2), 0.0))
for _ in range(400):
    i = rng.integers(4)
    x, t = X[i], XOR[i]
    e = t - predict(w, b, x)
    if e:
        w, b = w + e * x, b + e
        if right(w, b) > best[0]:
            best = (right(w, b), (w.copy(), b))
print(f"pocket: best weights {best[1][0]}, bias {best[1][1]}: right on {best[0]} of 4")
grid = np.linspace(-3, 3, 61)
most = max(right(np.array([a, c]), d) for a, c, d in itertools.product(grid, grid, grid))
print(f"grid of {len(grid) ** 3:,} lines: the most any gets right is {most} of 4")
