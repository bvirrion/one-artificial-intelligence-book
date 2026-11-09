"""Exercise 6: random features with a single output, classes 5-9 against 0-4."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s08_features import KS, data, features, min_norm  # noqa: E402

if __name__ == "__main__":
    x, y, test_x, test_y = data()
    target, truth = 2.0 * (y >= 5).double() - 1, 2.0 * (test_y >= 5).double() - 1
    print("features k   training error   test error   norm of the fit")
    for k in KS:
        coef, _ = min_norm(features(x, k), target[:, None])
        train = (features(x, k) @ coef)[:, 0].sign().ne(target).double().mean()
        out = torch.cat([features(p, k) @ coef for p in test_x.split(2_000)])[:, 0]
        test = out.sign().ne(truth).double().mean()
        print(f"{k:10,d}{train:17.3f}{test:13.3f}{coef.norm():18.1f}")
