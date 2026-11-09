"""A sin(2 pi t + phi) = p sin(2 pi t) + q cos(2 pi t): the model becomes linear, and one solve does the job."""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10


def model(q):
    a, b, c, A, phi = q
    return a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi)


def loss(q):
    return ((model(q) - Y) ** 2).mean()


def grad(q):
    a, b, c, A, phi = q
    e = model(q) - Y
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.mean(), (e * T).mean(), (e * T ** 2).mean(), (e * s).mean(), (e * A * co).mean()])


def solve():
    X = np.column_stack([np.ones(720), T, T ** 2, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])
    return X, np.linalg.lstsq(X, Y, rcond=None)[0]


def steps_to_within(target, factor=0.02, limit=50000):
    q = np.array([0.0, 0.0, 0.0, 0.1, 0.0])
    for step in range(limit):
        if loss(q) <= target:
            return step
        q = q - factor * grad(q)
    return limit


if __name__ == "__main__":
    X, w = solve()
    a, b, c, p, q = w
    print("a, b, c, p, q:", w.round(5))
    e = X @ w - Y
    best = (e ** 2).mean()
    print("loss, one solve:", best)
    A, phi = np.hypot(p, q), np.arctan2(q, p)
    print(f"A = sqrt(p^2 + q^2) = {A:.5f}, phi = atan2(q, p) = {phi:.5f}")
    print("loss at those five numbers:", loss(np.array([a, b, c, A, phi])))
    print("loss at (-A, phi + pi):", loss(np.array([a, b, c, -A, phi + np.pi])))
    print("loss at (A, phi + 2 pi):", loss(np.array([a, b, c, A, phi + 2 * np.pi])))
    for margin in (1.1, 1.01, 1.001):
        print(f"descent steps to within {margin} of it:", steps_to_within(margin * best))
    print("the condition number of the columns:", np.linalg.cond(X).round(1))
    Xn = np.column_stack([np.ones(720), t, t ** 2, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])
    print(f"the same columns with raw years: {np.linalg.cond(Xn):.3g}")
