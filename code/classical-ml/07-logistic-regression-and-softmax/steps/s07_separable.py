import numpy as np
from s01_blobs import blobs, sigmoid
from s03_gradient import gradient

X, y = blobs(seed=1)
X = X + np.where(y[:, None] == 1, [4.0, 0.0], [-4.0, 0.0])
w, b = np.zeros(2), 0.0
for step in range(1, 100001):
    g, gb = gradient(w, b, X, y)
    w, b = w - 0.5 * g, b - 0.5 * gb
    if step in (10, 100, 1000, 10000, 100000):
        p = sigmoid(X @ w + b)
        loss = -np.mean(y * np.log(p.clip(1e-300)) + (1 - y) * np.log((1 - p).clip(1e-300)))
        sure = np.abs(p - 0.5).min() + 0.5
        print(f"step {step:6d}  loss {loss:.2e}  weight norm {np.linalg.norm(w):6.2f}  least sure {sure:.6f}")
