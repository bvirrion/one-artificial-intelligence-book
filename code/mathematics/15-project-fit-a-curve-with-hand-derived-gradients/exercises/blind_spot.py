"""A gradient check at a special point can miss a wrong entry."""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10
NAMES = ["a", "b", "c", "A", "phi"]


def loss(q):
    a, b, c, A, phi = q
    return ((a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) - Y) ** 2).mean()


def grad(q, flip=-1.0):
    a, b, c, A, phi = q
    e = a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) - Y
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.mean(), (e * T).mean(), (e * T ** 2).mean(), (e * s).mean(), flip * (e * A * co).mean()])


def gap(q, h=1e-5):
    q = np.asarray(q, dtype=float)
    measured = np.zeros(5)
    for i in range(5):
        up, down = q.copy(), q.copy()
        up[i] += h
        down[i] -= h
        measured[i] = (loss(up) - loss(down)) / (2 * h)
    return np.abs(grad(q) - measured)


if __name__ == "__main__":
    print("the sign on phi is flipped in this gradient")
    for name, q in (("all zeros", np.zeros(5)), ("A = 0, the rest random", [0.3, -0.5, 0.2, 0.0, 0.7]),
                    ("all random", [0.3, -0.5, 0.2, 0.6, 0.7])):
        g = gap(q)
        print(f"{name:>24}: largest gap {g.max():.1e}  worst entry {NAMES[int(g.argmax())]}")
