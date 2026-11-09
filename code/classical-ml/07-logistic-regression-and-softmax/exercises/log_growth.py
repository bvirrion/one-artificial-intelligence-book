"""Exercise 7: on separable data the weight norm grows like log t, and the direction settles."""
import common  # noqa: F401
import numpy as np
from s01_blobs import blobs
from s03_gradient import gradient


def main():
    X, y = blobs(seed=1)
    X = X + np.where(y[:, None] == 1, [4.0, 0.0], [-4.0, 0.0])
    w, b = np.zeros(2), 0.0
    rows, last = [], None
    for step in range(1, 100001):
        g, gb = gradient(w, b, X, y)
        w, b = w - 0.5 * g, b - 0.5 * gb
        if step in (100, 1000, 10000, 100000):
            direction = w / np.linalg.norm(w)
            turn = 0.0 if last is None else float(np.degrees(np.arccos(np.clip(direction @ last, -1, 1))))
            rows.append((step, float(np.linalg.norm(w)), turn))
            last = direction
    return rows


if __name__ == "__main__":
    for step, norm, turn in main():
        print(f"step {step:6d} norm {norm:.3f} turned {turn:.2f} degrees since the last row")
