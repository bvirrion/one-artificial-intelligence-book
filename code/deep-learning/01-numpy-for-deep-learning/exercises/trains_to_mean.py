"""Exercise 8: the broadcast loss on uncentred features, at three seeds and a second learning rate."""
import numpy as np

for seed in (0, 1, 2):
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=2.0, size=(200, 1))
    y = 3.0 * x[:, 0] + 1.0 + 0.1 * rng.normal(size=200)
    w, b = 0.0, 0.0
    for _ in range(3000):
        err = w * x + b - y
        w -= 0.05 * 2 * (err * x).mean()
        b -= 0.05 * 2 * err.mean()
    loss = (err**2).mean()
    print(f"seed {seed}: w {w:.4f}  b {b:.4f}  mean of y {y.mean():.4f}  loss {loss:.4f}  var y {y.var():.4f}")
