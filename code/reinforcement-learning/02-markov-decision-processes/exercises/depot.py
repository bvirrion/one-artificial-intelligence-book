"""Weekend problem: a robot on a line with two depots, and the effective horizon rule."""
import math

import numpy as np


def depot_arrays(d1, d2, slip):
    """Squares -d1 .. d2 with the robot starting at 0. A slip keeps the robot in place."""
    n = d1 + d2 + 1
    start = d1
    P, r = np.zeros((n, 2, n)), np.zeros((n, 2))
    pay = {0: None, n - 1: None}
    for s in range(1, n - 1):
        for a, move in enumerate((-1, 1)):
            P[s, a, s + move] += 1 - slip
            P[s, a, s] += slip
    return P, r, start, pay


def values(d1, d2, r1, r2, gamma, slip=0.0):
    """Values at the start of going left to r1 and of going right to r2."""
    P, r, start, _ = depot_arrays(d1, d2, slip)
    n = len(P)
    r[1, 0] = (1 - slip) * r1
    r[n - 2, 1] = (1 - slip) * r2
    out = []
    for a in (0, 1):
        P_pi = P[np.arange(n), a]
        out.append(np.linalg.solve(np.eye(n) - gamma * P_pi, r[np.arange(n), a])[start])
    return out


def crossing(d1, d2, r1, r2, slip=0.0):
    low, high = 1e-6, 1 - 1e-9
    for _ in range(80):
        mid = (low + high) / 2
        near, far = values(d1, d2, r1, r2, mid, slip)
        low, high = (mid, high) if near > far else (low, mid)
    return mid


if __name__ == "__main__":
    print(" d1  d2   r1   r2   gamma*     H*   rule   H* - rule")
    for d1, d2, r1, r2 in ((2, 8, 5, 7), (2, 10, 5, 7), (3, 30, 5, 7), (2, 8, 5, 6), (2, 8, 5, 20),
                           (2, 3, 1, 10), (2, 3, 1, 100), (2, 3, 5, 6)):
        g = crossing(d1, d2, r1, r2)
        h = 1 / (1 - g)
        rule = (d2 - d1) / math.log(r2 / r1)
        print(f"{d1:3d} {d2:3d} {r1:4d} {r2:4d} {g:8.4f} {h:6.2f} {rule:6.2f} {h - rule:9.3f}")
    print("slip    gamma*   H*    H* (1 - slip)")
    for slip in (0.0, 0.1, 0.2, 0.3):
        g = crossing(2, 8, 5, 7, slip)
        print(f"{slip:4.1f} {g:8.4f} {1 / (1 - g):6.2f} {(1 - slip) / (1 - g):6.2f}")
    q = 0.9 * 0.9 / (1 - 0.1 * 0.9)
    print("gamma 0.9, slip 0.1, closed form near, far:", round(5 * q**2 / 0.9, 3), round(7 * q**8 / 0.9, 3))
    print("gamma 0.9, slip 0.1, solver near, far:     ", [round(float(x), 3) for x in values(2, 8, 5, 7, 0.9, 0.1)])
    q = (5 / 7) ** (1 / 6)
    print("crossing at slip 0.1 from the closed form:", round(q / (1 - 0.1 + 0.1 * q), 4))
