import numpy as np
from numpy.polynomial import chebyshev
from s06_validation import sample

rng = np.random.default_rng(1)
x, y = sample(30, rng)
t = 2 * x - 1
for degree in (15, 20, 25, 29):
    fit = chebyshev.chebfit(t, y, degree)
    print(f"degree {degree}: training error {np.mean((chebyshev.chebval(t, fit) - y) ** 2):.6f}")
