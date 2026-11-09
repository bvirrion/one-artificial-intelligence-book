"""Why the planted sign sends A to 0: phi runs until it is a quarter turn from the truth."""
import numpy as np

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10


def grad(q, flip=-1.0):
    a, b, c, A, phi = q
    e = a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi) - Y
    s = np.sin(2 * np.pi * t + phi)
    co = np.cos(2 * np.pi * t + phi)
    return 2 * np.array([e.mean(), (e * T).mean(), (e * T ** 2).mean(), (e * s).mean(), flip * (e * A * co).mean()])


def run(steps=10000):
    q = np.array([0.0, 0.0, 0.0, 0.1, 0.0])
    for _ in range(steps):
        q = q - 0.02 * grad(q)
    return q


def best_amplitude(phi, true_phi=1.004):
    """The A that minimises the loss at a fixed phi, on the fitted cycle: A_true cos(phi - true_phi)."""
    return 0.3004 * np.cos(phi - true_phi)


if __name__ == "__main__":
    q = run()
    gap = q[4] - 1.0004
    print(f"final phi {q[4]:.4f}; gap to the best phase {gap:.4f}; a quarter turn is {np.pi / 2:.4f}")
    print(f"best A at this phase: {best_amplitude(q[4], 1.0004):.5f}; final A: {q[3]:.5f}")
    for phi in (1.0004, 0.5, 0.0, -0.57):
        print(f"phi {phi:>7}: best A {best_amplitude(phi, 1.0004):.4f}")
