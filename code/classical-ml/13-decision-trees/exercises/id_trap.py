"""Weekend problem: the ID trap. What a column unique per row, or merely many-valued, gains by chance."""
import numpy as np
from s01_impurity import entropy
from s02_split import best_split
from s03_grow import grow
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def info_gain(column, y):
    after = sum(np.mean(column == v) * entropy(np.bincount(y[column == v])) for v in np.unique(column))
    return entropy(np.bincount(y)) - after


def split_info(column):
    return entropy(np.unique(column, return_counts=True)[1])


def labels():
    data = load_breast_cancer()
    _, _, ya, _ = train_test_split(data.data, data.target, test_size=0.4, random_state=0, stratify=data.target)
    return ya


def part_one(y):
    ids = np.arange(len(y))
    return entropy(np.bincount(y)), info_gain(ids, y), split_info(ids), np.log2(len(y))


def part_two(y, ks=(2, 4, 10, 30, 100, 341), draws=200, seed=0):
    """Random columns with k values, no link to the label: mean gain, the chi-squared estimate, mean ratio."""
    rng = np.random.default_rng(seed)
    n, rows = len(y), []
    for k in ks:
        cols = [rng.permutation(np.arange(n) % k) for _ in range(draws)]
        gains = np.array([info_gain(c, y) for c in cols])
        ratios = gains / np.array([split_info(c) for c in cols])
        rows.append((k, gains.mean(), (k - 1) / (2 * n * np.log(2)), ratios.mean()))
    return rows


def sorted_file(seed=0):
    _, y = load_breast_cancer(return_X_y=True)
    y = np.sort(y)
    row = np.arange(len(y)).astype(float)[:, None]
    ra, rb, ya, yb = train_test_split(row, y, test_size=0.4, random_state=seed)
    gain, _, t = best_split(ra, ya, np.array([0, 1]))
    inside = np.mean((rb[:, 0] > t).astype(int) == yb)
    fresh = np.arange(len(y), len(y) + 200)  # next month's rows: numbered after the file, of either class
    rng = np.random.default_rng(seed)
    yf = rng.binomial(1, y.mean(), 200)
    outside = np.mean((fresh > t).astype(int) == yf)
    gini = 1 - np.mean(ya) ** 2 - (1 - np.mean(ya)) ** 2
    return gain, gini, t, inside, outside, yf.mean()


def part_four(y):
    """A near-constant column: three rows of one class set apart. Small gain, tiny split information.

    Then the gains and ratios of the 30 binned real columns, for a rule that keeps only columns of average gain."""
    zero = np.flatnonzero(y == 0)[:3]
    col = np.zeros(len(y), int)
    col[zero] = 1
    data = load_breast_cancer()
    Xa, _, ya, _ = train_test_split(data.data, data.target, test_size=0.4, random_state=0, stratify=data.target)
    edges = np.quantile(Xa, [0.25, 0.5, 0.75], axis=0)
    binned = np.stack([np.searchsorted(edges[:, j], Xa[:, j]) for j in range(Xa.shape[1])], axis=1)
    gains = np.array([info_gain(binned[:, j], ya) for j in range(binned.shape[1])])
    ratios = gains / np.array([split_info(binned[:, j]) for j in range(binned.shape[1])])
    three = info_gain(col, y)
    return (three, split_info(col), three / split_info(col), gains.min(), gains.mean(), ratios.max(),
            int(np.sum(ratios < three / split_info(col))))


def numeric_id():
    """The customer number of the chapter as one more numeric column, under binary questions."""
    data = load_breast_cancer()
    ids = np.random.default_rng(1).permutation(len(data.target))
    Xa, _, ya, _, ia, _ = train_test_split(data.data, data.target, ids, test_size=0.4, random_state=0,
                                           stratify=data.target)
    tree, asked = grow(np.c_[Xa, ia], ya, np.array([0, 1])), []

    def walk(node):
        if "feature" in node:
            asked.append(node["feature"] == Xa.shape[1])
            walk(node["left"])
            walk(node["right"])

    walk(tree)
    return len(asked), sum(asked)


def main():
    y = labels()
    return part_one(y), part_two(y), sorted_file(), part_four(y), numeric_id()


if __name__ == "__main__":
    one, two, three, four, five = main()
    print("H(Y) {:.4f}  id gain {:.4f}  id split info {:.4f}  log2 n {:.4f}".format(*one))
    for row in two:
        print("k {:3d}  mean gain {:.4f}  estimate {:.4f}  mean ratio {:.4f}".format(*row))
    print("sorted file: gain {:.4f} of Gini {:.4f} at {:.1f}, inside {:.3f},"
          " next month {:.3f} (share of ones {:.3f})".format(*three))
    print("three rows apart: gain {:.4f}  split info {:.4f}  ratio {:.4f};"
          " real columns: least gain {:.4f}, mean gain {:.4f}, best ratio {:.4f}, ratios below it {:d}".format(*four))
    print("numeric id under binary questions: {:d} questions, {:d} on the id".format(*five))
