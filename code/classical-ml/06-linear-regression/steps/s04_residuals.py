import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, split


def binned(temp, residual, bins=8):
    edges = np.linspace(temp.min(), temp.max(), bins + 1)
    where = np.digitize(temp, edges[1:-1])
    return [(edges[b], residual[where == b].mean()) for b in range(bins)]


if __name__ == "__main__":
    table = make_rentals()
    temp, count = table["temp"], table["count"]
    X = np.column_stack([np.ones_like(temp), temp])
    train, test = split(len(count))
    residual = count[test] - X[test] @ fit(X[train], count[train])
    for left, mean in binned(temp[test], residual):
        print(f"temp from {left:.2f}: mean residual {mean:+7.0f}")
