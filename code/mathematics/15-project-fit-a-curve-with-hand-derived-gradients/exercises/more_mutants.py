"""Four more wrong gradients, not signs: what the check says, and what training shows."""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10


def loss(q):
    a, b, c, A, phi = q
    return ((a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) - Y) ** 2).mean()


def right(q):
    a, b, c, A, phi = q
    e = a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) - Y
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.mean(), (e * T).mean(), (e * T ** 2).mean(), (e * s).mean(), (e * A * co).mean()])


def forget_two(q):
    return right(q) / 2


def forget_A(q):
    g = right(q)
    g[4] = g[4] / q[3] if q[3] != 0 else 0.0
    return g


def t_for_t2(q):
    a, b, c, A, phi = q
    e = a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) - Y
    g = right(q)
    g[2] = 2 * (e * T).mean()
    return g


def swap(q):
    a, b, c, A, phi = q
    e = a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) - Y
    g = right(q)
    g[3] = 2 * (e * np.cos(2 * np.pi * t + phi)).mean()
    return g


def num_grad(q, h=1e-5):
    q = np.asarray(q, dtype=float)
    g = np.zeros(5)
    for i in range(5):
        up, down = q.copy(), q.copy()
        up[i] += h
        down[i] -= h
        g[i] = (loss(up) - loss(down)) / (2 * h)
    return g


MUTANTS = (("the factor 2 dropped", forget_two), ("A dropped from phi's entry", forget_A),
           ("T where T^2 belongs", t_for_t2), ("cos where sin belongs", swap))

if __name__ == "__main__":
    points = np.random.default_rng(0).normal(size=(5, 5))
    print("                  mutant  caught   loss after 3000   A in original units")
    for name, wrong in MUTANTS:
        caught = all(np.abs(wrong(p) - num_grad(p)).max() > 1e-6 for p in points)
        q = np.array([0.0, 0.0, 0.0, 0.1, 0.0])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for _ in range(3000):
                q = q - 0.02 * wrong(q)
        print(f"{name:>24}  {caught!s:>6}   {loss(q):>15.5g}   {10 * q[3]:>10.4g}")
