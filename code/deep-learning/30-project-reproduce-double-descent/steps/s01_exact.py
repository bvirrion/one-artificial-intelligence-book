import functools

import torch
from lab.images import load_digits

KS = (25, 50, 100, 150, 200, 225, 250, 275, 300, 400, 450, 500, 550, 600, 800, 1_000, 2_000,
      5_000)
ONE_HOT = torch.eye(10, dtype=torch.float64)


def digits(n):
    """The first n of the 1,400 training digits and all 397 test digits, as rows of 64."""
    train_x, train_y, test_x, test_y = load_digits()
    return train_x[:n].flatten(1).double(), train_y[:n], test_x.flatten(1).double(), test_y


@functools.cache
def directions(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(64, max(KS), generator=g, dtype=torch.float64)


def features(x, k):
    """k random ReLU features of the 64 pixels: the same directions for every n."""
    return torch.relu(x @ directions()[:, :k] / 8)


def fit(phi, y, ridge=0.0):
    """Least squares on one-hot targets through the SVD: the smallest-norm fit, or ridge."""
    u, s, vh = torch.linalg.svd(phi, full_matrices=False)
    keep = s > s[0] * 1e-12
    shrink = s[keep] / (s[keep] ** 2 + ridge)
    return vh[keep].T @ (shrink[:, None] * (u[:, keep].T @ ONE_HOT[y]))


def curve(n, ridge=0.0):
    """For every k: training error, test error and test squared loss."""
    x, y, test_x, test_y = digits(n)
    rows = []
    for k in KS:
        coef = fit(features(x, k), y, ridge)
        train, test = features(x, k) @ coef, features(test_x, k) @ coef
        loss = 0.5 * ((test - ONE_HOT[test_y]) ** 2).sum(1).mean().item()
        rows.append((k, train.argmax(1).ne(y).double().mean().item(),
                     test.argmax(1).ne(test_y).double().mean().item(), loss))
    return rows


if __name__ == "__main__":
    print("n = 500 digits: features k   training error   test error   test loss")
    for k, train, test, loss in curve(500):
        print(f"{k:28,d}{train:17.3f}{test:13.3f}{loss:12.3f}")
