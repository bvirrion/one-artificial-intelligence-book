import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, split
from s06_more import design


def negative_log_likelihood(residual, sigma):
    n = residual.size
    return n / 2 * np.log(2 * np.pi * sigma**2) + np.sum(residual**2) / (2 * sigma**2)


if __name__ == "__main__":
    table = make_rentals()
    X, count = design(table), table["count"]
    train, test = split(len(count))
    w = fit(X[train], count[train])
    other = w + 25.0
    for sigma in (500.0, 1000.0):
        a, b = (count[train] - X[train] @ v for v in (w, other))
        gap = negative_log_likelihood(b, sigma) - negative_log_likelihood(a, sigma)
        predicted = (np.sum(b**2) - np.sum(a**2)) / (2 * sigma**2)
        print(f"sigma {sigma:6.0f}: gap in NLL {gap:9.3f}  gap in sum of squares / 2 sigma^2 {predicted:9.3f}")
    residual = count[train] - X[train] @ w
    print(f"estimated sigma {np.sqrt(np.sum(residual**2) / (len(train) - X.shape[1])):.0f}")
