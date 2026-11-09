import numpy as np

rng = np.random.default_rng(0)
n = 1000
w, x = rng.normal(size=n), rng.normal(size=n)
y = 1.0


def loss(w):
    return (w @ x - y) ** 2


e = w @ x - y
gradient = 2 * e * x

h = 1e-6
check = [(loss(w + h * d) - loss(w - h * d)) / (2 * h) for d in np.eye(n)[:3]]
print("backward formula:", gradient[:3])
print("finite differences:", np.array(check))
print("largest difference over those three:", np.abs(gradient[:3] - check).max())
