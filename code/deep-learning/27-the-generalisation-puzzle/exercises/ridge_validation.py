"""Exercise 5: the ridge chosen on 1,000 validation images, at every k."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.images import load_fashion  # noqa: E402
from s08_features import KS, features, sweep  # noqa: E402

RIDGES = [0.0] + [10.0 ** e for e in range(-4, 3)]


def errors(coefs, k, images, labels):
    """Error of every ridge's coefficients (k, 10, len(RIDGES)), features computed once."""
    wrong = torch.zeros(len(RIDGES))
    for part, truth in zip(images.split(2_000), labels.split(2_000), strict=True):
        out = torch.einsum("nk,kcr->ncr", features(part, k), coefs)
        wrong += out.argmax(1).ne(truth[:, None]).sum(0)
    return wrong / len(labels)


if __name__ == "__main__":
    train_x, train_y, test_x, test_y = load_fashion()
    flat = lambda images: images.flatten(1).double()  # noqa: E731
    x, y, val_x, val_y = flat(train_x[:1_000]), train_y[:1_000], flat(train_x[1_000:2_000]),\
        train_y[1_000:2_000]
    test_x = flat(test_x)
    plain = {row["k"]: row["test"] for row in sweep()}
    print("features k   ridge chosen   validation   test   minimum norm")
    for k in KS:
        u, s, vh = torch.linalg.svd(features(x, k), full_matrices=False)
        keep = s > s[0] * 1e-12
        u, s, vh = u[:, keep], s[keep], vh[keep]
        proj = u.T @ torch.eye(10, dtype=torch.float64)[y]
        shrink = torch.stack([s / (s ** 2 + r) for r in RIDGES], 1)  # (rank, ridges)
        coefs = torch.einsum("rk,rq,rc->kcq", vh, shrink, proj)
        val = errors(coefs, k, val_x, val_y)
        best = int(val.argmin())
        test = errors(coefs[:, :, best:best + 1].expand(-1, -1, len(RIDGES)), k, test_x,
                      test_y)[0]
        print(f"{k:10,d}{RIDGES[best]:15g}{val[best]:13.3f}{test:7.3f}{plain[k]:15.3f}")
