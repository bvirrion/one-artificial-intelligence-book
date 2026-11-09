import numpy as np
from s02_ridge import ridge
from s06_coordinate import lasso

rng = np.random.default_rng(1)
n = 100
counts = {"first": 0, "second": 0, "both": 0, "neither": 0}
ridge_first = []
for _ in range(50):
    common = rng.normal(size=n)
    a, c = common + rng.normal(0, 0.1, n), common + rng.normal(0, 0.1, n)
    X = np.column_stack([a, c])
    y = a + c + rng.normal(0, 1, n)
    w = lasso(X, y, 0.5)[0]
    key = {(True, False): "first", (False, True): "second", (True, True): "both", (False, False): "neither"}
    counts[key[(bool(w[0] != 0), bool(w[1] != 0))]] += 1
    ridge_first.append(ridge(X, y, 10.0)[0])
print("lasso keeps, over 50 resamples of a correlated pair:", counts)
mean, spread = np.mean(ridge_first, axis=0), np.std(ridge_first, axis=0)
print("ridge's two coefficients, mean and spread:", np.round(mean, 3), np.round(spread, 3))
