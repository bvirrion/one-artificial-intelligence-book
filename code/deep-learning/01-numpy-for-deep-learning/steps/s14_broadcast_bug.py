import numpy as np

rng = np.random.default_rng(0)
N = 200
x = rng.normal(size=(N, 1))
y = 3.0 * x[:, 0] + 1.0 + 0.1 * rng.normal(size=N)


def fit(target):
    w, b = 0.0, 0.0
    for _ in range(300):
        err = (w * x + b) - target
        w -= 0.1 * 2 * (err * x).mean()
        b -= 0.1 * 2 * err.mean()
    return f"w {w:.3f}  b {b:.3f}  err shape {err.shape}  loss {(err**2).mean():.3f}"


print("y has shape", y.shape, " mean of y", y.mean().round(3))
print("target (N,):  ", fit(y))
print("target (N, 1):", fit(y[:, None]))
print("variance of y", y.var().round(3))
