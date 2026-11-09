import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, split
from s06_more import design


def coverage(lower_z, table=None, seed=0):
    """Fraction of test days inside the mean plus or minus z sigma."""
    table = make_rentals() if table is None else table
    X, count = design(table), table["count"]
    train, test = split(len(count), seed)
    w = fit(X[train], count[train])
    sigma = np.sqrt(np.sum((count[train] - X[train] @ w) ** 2) / (len(train) - X.shape[1]))
    return np.mean(np.abs(count[test] - X[test] @ w) <= lower_z * sigma)


if __name__ == "__main__":
    for nominal, z in ((0.50, 0.674), (0.80, 1.282), (0.90, 1.645), (0.95, 1.960)):
        print(f"nominal {nominal:.2f}  measured {coverage(z):.3f}")
