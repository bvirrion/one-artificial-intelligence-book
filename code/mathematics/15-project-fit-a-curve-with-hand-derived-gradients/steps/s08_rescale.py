"""Fit a seasonal curve with a gradient derived by hand."""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10


def model(p):
    a, b, c, A, phi = p
    return a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi)


def loss(p):
    return ((model(p) - Y) ** 2).mean()


def grad(p):
    a, b, c, A, phi = p
    e = model(p) - Y
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.mean(), (e * T).mean(), (e * T ** 2).mean(), (e * s).mean(), (e * A * co).mean()])


def num_hess(gradient, x, h=1e-5):
    columns = []
    for j in range(x.size):
        up, down = x.copy(), x.copy()
        up[j] += h
        down[j] -= h
        columns.append((gradient(up) - gradient(down)) / (2 * h))
    return np.column_stack(columns)


p = np.array([0.0, 0.0, 0.0, 0.1, 0.0])
H = num_hess(grad, p)
top = np.linalg.eigvalsh((H + H.T) / 2)[-1]
print(f"curvature in c: {2 * (T ** 4).mean():.3g}  in a: 2.0")
print(f"top curvature: {top:.3g}  so a factor below {2 / top:.3g}")
print(f"the loss at the start: {loss(p):.3f}")
