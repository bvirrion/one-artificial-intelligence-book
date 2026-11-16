import torch
from s01_points import points

LIM, BINS = 3.0, 30  # a square of side 6 cut into 30 x 30 cells


def cell(x):
    """The row and column of the cell holding each point."""
    ij = ((x + LIM) / (2 * LIM) * BINS).floor().long()
    return ij.clamp(0, BINS - 1)


def fit(train):
    """Density of a cell = its share of the training points / its area."""
    counts = torch.zeros(BINS, BINS)
    ij = cell(train)
    counts.index_put_((ij[:, 0], ij[:, 1]), torch.ones(len(train)), accumulate=True)
    area = (2 * LIM / BINS) ** 2
    return counts / (len(train) * area)


def log_likelihood(density, x):
    ij = cell(x)
    return density[ij[:, 0], ij[:, 1]].log()


if __name__ == "__main__":
    train, test = points()
    density = fit(train)
    print(f"cells: {BINS * BINS}, empty: {(density == 0).sum().item()}")
    print(
        f"density sums to {(density.sum() * (2 * LIM / BINS) ** 2).item():.3f}"
        " over the square"
    )
    print(f"train log-likelihood: {log_likelihood(density, train).mean().item():.3f}")
    test_ll = log_likelihood(density, test)
    print(f"test log-likelihood: {test_ll.mean().item():.3f}")
    print(f"test points in empty cells: {torch.isinf(test_ll).sum().item()}")
