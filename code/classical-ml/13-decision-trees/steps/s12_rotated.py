import numpy as np
from s03_grow import grow
from s04_predict import leaves, predict


def table(angle, n, seed):
    """Points in a square, labelled by which side of a line through the centre they fall."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    theta = np.radians(angle)
    return X, (X @ np.array([np.cos(theta), np.sin(theta)]) > 0).astype(int)


if __name__ == "__main__":
    print("angle  leaves  test")
    for angle in (0, 10, 20, 30, 45):
        Xa, ya = table(angle, 1000, 0)
        Xb, yb = table(angle, 5000, 1)
        tree = grow(Xa, ya, np.array([0, 1]))
        print(f"{angle:5d} {leaves(tree):7d} {np.mean(predict(tree, Xb, np.array([0, 1])) == yb):6.3f}")
