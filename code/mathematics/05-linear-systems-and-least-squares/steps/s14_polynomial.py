"""Curves are least squares too: the model is linear in its coefficients."""
import numpy as np

rng = np.random.default_rng(1)
x = np.linspace(-1, 1, 20)
y = 1.0 - 2.0 * x + 3.0 * x ** 2 + 0.2 * rng.normal(size=20)
x_new = np.linspace(-1, 1, 201)
y_new = 1.0 - 2.0 * x_new + 3.0 * x_new ** 2
for degree in (1, 2, 5, 15):
    V = np.vander(x, degree + 1, increasing=True)
    c = np.linalg.lstsq(V, y, rcond=None)[0]
    fit = np.linalg.norm(y - V @ c) / np.sqrt(20)
    off = np.linalg.norm(y_new - np.vander(x_new, degree + 1, increasing=True) @ c) / np.sqrt(201)
    print(f"degree {degree:>2}: error on the 20 points {fit:.3f}; off the true curve {off:.3f}")
