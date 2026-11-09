"""Exercise 5: one sigma for all days: right on average, wrong on quiet days and on busy ones."""
import common  # noqa: F401
import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, split
from s06_more import design


def main(repeats=30):
    z = 1.645
    rows = {"quiet": [], "middle": [], "busy": [], "all": []}
    for seed in range(repeats):
        table = make_rentals(seed)
        X, y = design(table), table["count"]
        train, test = split(len(y), seed)
        w = fit(X[train], y[train])
        sigma = np.sqrt(np.sum((y[train] - X[train] @ w) ** 2) / (len(train) - X.shape[1]))
        mean = X[test] @ w
        inside = np.abs(y[test] - mean) <= z * sigma
        low, high = np.quantile(mean, [1 / 3, 2 / 3])
        rows["quiet"].append(inside[mean < low].mean())
        rows["middle"].append(inside[(mean >= low) & (mean < high)].mean())
        rows["busy"].append(inside[mean >= high].mean())
        rows["all"].append(inside.mean())
    return {k: float(np.mean(v)) for k, v in rows.items()}


if __name__ == "__main__":
    print({k: round(v, 3) for k, v in main().items()})
