"""Saturation: the cart-pole's LQR from starts with the cart still and the pole tilted, with
the force clipped to 10 N and with no limit. A start counts as caught when after 10 s the
pole is within 1 degree of upright and the cart within the 2.4 m track; the pole may lean as
far as it likes on the way (no 12-degree rule here). A grid of angles and pole speeds."""
import numpy as np
from controlkit import dlqr, linearise
from lab.rl_control import X_LIMIT, advance

A, B = linearise(lambda x, u: advance(x, u[0]), np.zeros(4), [0.0])
K = dlqr(A, B, np.diag([1.0, 0.1, 10.0, 0.1]), np.array([[0.01]]))[0]


def caught(angle, speed, limit):
    x = np.array([[0.0, 0.0, a, w] for a in angle for w in speed])
    alive = np.ones(len(x), bool)
    for _ in range(500):
        u = np.clip(-(x @ K.T)[:, 0], -limit, limit)
        x = advance(x, u)
        alive &= (np.abs(x[:, 0]) < X_LIMIT) & (np.abs(x[:, 2]) < np.pi / 2)
        x[~alive] = 0.0                                  # a lost start stays lost
    return (alive & (np.abs(x[:, 2]) < np.radians(1))).reshape(len(angle), len(speed))


angles, speeds = np.radians(np.arange(0, 61, 1.0)), np.arange(-3, 3.01, 0.1)
for limit in (10.0, np.inf):
    grid = caught(angles, speeds, limit)
    still = grid[:, np.argmin(np.abs(speeds))]
    print(f"force limit {limit:>4} N: {grid.mean():.1%} of the grid caught; at rest, up to "
          f"{np.degrees(angles[still].max()):.0f} deg")
