import numpy as np
from s01_explode import least_squares, powers, predict, sample
from s02_ridge import ridge

rng = np.random.default_rng(0)
x, y = sample(20, rng)
X, X_new = powers(x), powers(np.linspace(0, 1, 200))
units = np.ones(12)
units[0] = 1000.0  # the same first column, in other units
gap = np.abs(predict(*least_squares(X, y), X_new) - predict(*least_squares(X * units, y), X_new * units)).max()
print(f"least squares: largest change in a prediction {gap:.6f}")
strength = 0.01
gap = np.abs(predict(*ridge(X, y, strength), X_new) - predict(*ridge(X * units, y, strength), X_new * units)).max()
print(f"ridge:         largest change in a prediction {gap:.6f}")
scale, scaled = X.std(axis=0), (X * units).std(axis=0)
gap = np.abs(predict(*ridge(X / scale, y, strength), X_new / scale)
             - predict(*ridge(X * units / scaled, y, strength), X_new * units / scaled)).max()
print(f"ridge, each column divided by its spread: {gap:.6f}")
