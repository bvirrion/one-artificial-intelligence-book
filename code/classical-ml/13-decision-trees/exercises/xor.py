"""Exercise 4: on a chequerboard no single question helps, so where a greedy tree starts is luck."""
import numpy as np
from s02_split import best_split
from s03_grow import grow
from s04_predict import leaves, predict


def board(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    return X, ((X[:, 0] > 0) == (X[:, 1] > 0)).astype(int)


def main(boards=12):
    classes = np.array([0, 1])
    rows = []
    for s in range(boards):  # twelve boards of 400 training points, each with its own test board
        Xa, ya = board(400, 2 * s)
        Xb, yb = board(4000, 2 * s + 1)
        gain, _, threshold = best_split(Xa, ya, classes)
        two = np.mean(predict(grow(Xa, ya, classes, max_depth=2), Xb, classes) == yb)
        full = grow(Xa, ya, classes)
        rows.append((gain, threshold, float(two), leaves(full), float(np.mean(predict(full, Xb, classes) == yb))))
    return rows


if __name__ == "__main__":
    for row in main():
        print("gain {:.4f}  first cut {:+.3f}  depth two {:.3f}  full tree {:d} leaves, {:.3f}".format(*row))
