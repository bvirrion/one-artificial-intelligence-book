import functools
import json
from pathlib import Path

import torch
from lab.images import load_fashion
from lab.runcache import atomic_json, cache_dir, fingerprint
from s01_fit import corrupt

KS = (10, 50, 100, 200, 500, 800, 950, 1_000, 1_050, 1_200, 2_000, 4_000, 10_000, 20_000)


def data(n=1_000, noise=0.0):
    """n training images with their labels, a fraction `noise` redrawn; the 10,000 test."""
    train_x, train_y, test_x, test_y = load_fashion()
    flat = lambda images: images.flatten(1).double()  # noqa: E731
    return flat(train_x[:n]), corrupt(train_y[:n], noise), flat(test_x), test_y


@functools.cache
def weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(784, max(KS), generator=g, dtype=torch.float64) / 28


def features(images, k):
    """k random ReLU features: max(0, v.x) for k fixed Gaussian directions v."""
    return torch.relu(images @ weights()[:, :k])


def min_norm(phi, targets, ridge=0.0):
    """Least squares by SVD: the coefficients of smallest norm (ridge 0), and the
    singular values of phi."""
    u, s, vh = torch.linalg.svd(phi, full_matrices=False)
    keep = s > s[0] * 1e-12
    shrink = s[keep] / (s[keep] ** 2 + ridge)
    return vh[keep].T @ (shrink[:, None] * (u[:, keep].T @ targets)), s


def error(coef, k, images, labels):
    """The fraction of images whose largest output is not their label, 2,000 at a time."""
    parts = zip(images.split(2_000), labels.split(2_000), strict=True)
    wrong = sum((features(p, k) @ coef).argmax(1).ne(t).sum().item() for p, t in parts)
    return wrong / len(labels)


def sweep(n=1_000, noise=0.0, ridge=0.0):
    """Every k of KS: training and test error, the norm of the fit, the smallest singular
    value. Kept in the lab cache."""
    path = cache_dir() / f"dl27-rf-{fingerprint(Path(__file__), n, noise, ridge)}.json"
    if not path.exists():
        x, y, test_x, test_y = data(n, noise)
        rows = []
        for k in KS:
            coef, s = min_norm(features(x, k), torch.eye(10, dtype=torch.float64)[y], ridge)
            rows.append({"k": k, "train": error(coef, k, x, y), "norm": coef.norm().item(),
                         "test": error(coef, k, test_x, test_y), "smallest": s[-1].item()})
        atomic_json(rows, path)
    return json.loads(path.read_text())


if __name__ == "__main__":
    print("features k   k / n   training error   test error")
    for row in sweep():
        k = row["k"]
        print(f"{k:10,d}{k / 1_000:8.2f}{row['train']:17.3f}{row['test']:13.3f}")
