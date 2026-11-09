"""Add a second harmonic: two more partials by hand, checked; and what the fit does with them."""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10


def model(q):
    a, b, c, A, phi, B, psi = q
    return a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) + B * np.sin(4 * np.pi * t + psi)


def loss(q):
    return ((model(q) - Y) ** 2).mean()


def grad(q):
    a, b, c, A, phi, B, psi = q
    e = model(q) - Y
    s1, c1 = np.sin(2 * np.pi * t + phi), np.cos(2 * np.pi * t + phi)
    s2, c2 = np.sin(4 * np.pi * t + psi), np.cos(4 * np.pi * t + psi)
    return 2 * np.array([e.mean(), (e * T).mean(), (e * T ** 2).mean(), (e * s1).mean(), (e * A * c1).mean(),
                         (e * s2).mean(), (e * B * c2).mean()])


def num_grad(q, h=1e-5):
    q = np.asarray(q, dtype=float)
    g = np.zeros(7)
    for i in range(7):
        up, down = q.copy(), q.copy()
        up[i] += h
        down[i] -= h
        g[i] = (loss(up) - loss(down)) / (2 * h)
    return g


def fit(steps=10000):
    q = np.array([0.0, 0.0, 0.0, 0.1, 0.0, 0.1, 0.0])
    for _ in range(steps):
        q = q - 0.02 * grad(q)
    return q


if __name__ == "__main__":
    point = np.random.default_rng(1).normal(size=7)
    print(f"largest gap of the formula at one random point: {np.abs(grad(point) - num_grad(point)).max():.1e}")
    q = fit()
    print(f"loss {loss(q):.6f}; five-parameter loss was 0.000861")
    print(f"second harmonic amplitude in the original units: {10 * q[5]:.4f}; first {10 * q[3]:.4f}")
