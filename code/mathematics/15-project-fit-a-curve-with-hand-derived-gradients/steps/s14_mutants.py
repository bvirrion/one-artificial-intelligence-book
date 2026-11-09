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


def num_grad(f, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


def flipped(i):
    def wrong(p):
        g = grad(p)
        g[i] = -g[i]
        return g
    return wrong


names = ["a", "b", "c", "A", "phi"]
check_rng = np.random.default_rng(0)
points = check_rng.normal(size=(5, 5))
print("flip  caught by the check  loss after 10  after 100  after 300  after 3000")
for i, name in enumerate(names):
    wrong = flipped(i)
    caught = all(np.abs(wrong(p) - num_grad(loss, p)).max() > 1e-6 for p in points)
    p = np.array([0.0, 0.0, 0.0, 0.1, 0.0])
    values = []
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(3001):
            if step in (10, 100, 300, 3000):
                values.append(loss(p))
            p = p - 0.02 * wrong(p)
    print(f"{name:>4}  {caught!s:>21}  " + "  ".join(f"{v:9.3g}" for v in values))
