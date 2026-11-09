import numpy as np
from s01_explode import mse, powers, sample
from s02_ridge import ridge

rng = np.random.default_rng(0)
x, y = sample(20, rng)
x_new, y_new = sample(1000, rng)
X, X_new = powers(x), powers(x_new)
offset = 100.0  # the labels now have a large mean, as counts or prices do
strength = 0.1
w, b = ridge(X, y + offset, strength)
print(f"intercept left out of the penalty: intercept {b:7.2f}  test error {mse(w, b, X_new, y_new + offset):9.4f}")
full = np.column_stack([np.ones(len(x)), X])
v = np.linalg.solve(full.T @ full + strength * np.eye(13), full.T @ (y + offset))
error = mse(v[1:], v[0], X_new, y_new + offset)
print(f"intercept inside the penalty:      intercept {v[0]:7.2f}  test error {error:9.4f}")
