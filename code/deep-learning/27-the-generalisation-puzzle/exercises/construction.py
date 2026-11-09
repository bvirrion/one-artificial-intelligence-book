"""Exercise 1: Zhang et al.'s Theorem 1, a ReLU network with 2n + d weights that fits any
n labels, built by hand on the 2,000 training images."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_fit import test_x, test_y, x, y  # noqa: E402


def construct(inputs, targets, seed=0):
    """a: one random direction; b: a threshold below each projected point; w: the output
    weights, from a lower-triangular system. f(v) = sum_j w_j relu(a.v - b_j)."""
    a = torch.randn(inputs.shape[1], generator=torch.Generator().manual_seed(seed),
                    dtype=torch.float64)
    z = inputs.double() @ a
    order = z.argsort()
    zs = z[order]
    assert (zs.diff() > 0).all(), "two images project to the same point"
    b = torch.cat([zs[:1] - 1, (zs[:-1] + zs[1:]) / 2])  # b_1 < z_1 < b_2 < z_2 < ...
    lower = torch.relu(zs[:, None] - b[None, :])  # lower[i, j] > 0 exactly when j <= i
    w = torch.linalg.solve_triangular(lower, targets[order].double()[:, None], upper=False)
    return a, b, w[:, 0]


def network(a, b, w, inputs):
    return torch.relu(inputs.double() @ a[:, None] - b[None, :]) @ w


if __name__ == "__main__":
    n, d = x.shape
    print(f"weights 2n + d = {2 * n + d:,} for n = {n:,} images of d = {d} pixels")
    for name, labels in (("random signs", torch.randint(2, (n,), generator=torch.Generator()
                                                       .manual_seed(10))),
                         ("classes 5-9 against 0-4", (y >= 5).long())):
        targets = 2.0 * labels - 1
        a, b, w = construct(x, targets)
        fitted = network(a, b, w, x)
        train = (fitted.sign() == targets).double().mean().item()
        test = (network(a, b, w, test_x).sign() == 2.0 * (test_y >= 5) - 1).double().mean()
        print(f"{name:24s} largest training residual {(fitted - targets).abs().max():.1e},"
              f" train {train:.3f}, test on 5-9 against 0-4 {test:.3f}")
