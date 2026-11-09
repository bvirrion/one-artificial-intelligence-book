import json
from pathlib import Path

import torch
from lab.images import load_fashion
from lab.runcache import atomic_json, cache_dir, fingerprint
from s08_features import features, min_norm

KS = (10, 100, 200, 500, 800, 950, 1_000, 1_050, 1_200, 2_000, 4_000)
SETS = 8  # disjoint training sets of 1,000 images
STEPS = Path(__file__).parent


def outputs(k, x, y, test_x):
    """The test outputs of the fit on each of the SETS training sets: (SETS, n_test, 10)."""
    one_hot = torch.eye(10, dtype=torch.float64)
    fits = [min_norm(features(x[i::SETS], k), one_hot[y[i::SETS]])[0] for i in range(SETS)]
    return torch.stack([features(test_x, k) @ coef for coef in fits])


def decompose():
    """Squared test error of the one-hot outputs, split into bias and variance over the
    training sets, on 2,000 test images, both unbiased; kept in the lab cache."""
    key = fingerprint(STEPS / "s13_bias_variance.py", STEPS / "s08_features.py")
    path = cache_dir() / f"dl27-bv-{key}.json"
    if not path.exists():
        train_x, train_y, test_x, test_y = load_fashion()
        x, y = train_x[:1_000 * SETS].flatten(1).double(), train_y[:1_000 * SETS]
        test_x, truth = test_x[:2_000].flatten(1).double(), test_y[:2_000]
        target, rows = torch.eye(10, dtype=torch.float64)[truth], []
        for k in KS:
            out = outputs(k, x, y, test_x)
            mean = out.mean(0)  # an estimate: its own error adds variance / SETS
            variance = ((out - mean) ** 2).sum(2).mean().item() * SETS / (SETS - 1)
            off = ((mean - target) ** 2).sum(1).mean().item()
            rows.append({"k": k, "bias": off - variance / SETS, "variance": variance})
        atomic_json(rows, path)
    return json.loads(path.read_text())


if __name__ == "__main__":
    print("features k   bias squared   variance   sum")
    for row in decompose():
        print(f"{row['k']:10,d}{row['bias']:15.3f}{row['variance']:11.3f}"
              f"{row['bias'] + row['variance']:9.3f}")
