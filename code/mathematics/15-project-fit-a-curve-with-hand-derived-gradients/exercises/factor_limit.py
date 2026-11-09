"""The top curvature said about 0.06. Does the run agree?"""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10


def loss(q):
    a, b, c, A, phi = q
    return ((a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) - Y) ** 2).mean()


def grad(q):
    a, b, c, A, phi = q
    e = a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) - Y
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.mean(), (e * T).mean(), (e * T ** 2).mean(), (e * s).mean(), (e * A * co).mean()])


def final(factor, steps=2000):
    q = np.array([0.0, 0.0, 0.0, 0.1, 0.0])
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(steps):
            q = q - factor * grad(q)
        return loss(q)


if __name__ == "__main__":
    for factor in (0.02, 0.05, 0.059, 0.06, 0.07):
        print(f"factor {factor}: loss after 2000 steps {final(factor):.4g}")
