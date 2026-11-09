"""Exercise 4: class-balanced subsets against random ones, at 30 and 100 labels."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.probe import linear_probe  # noqa: E402
from s01_design import SEEDS, labelled_y, subset, test_y  # noqa: E402
from s02_baselines import untrained  # noqa: E402
from s04_contrastive import contrastive  # noqa: E402
from s05_noncontrastive import vicreg  # noqa: E402


def balanced(n, seed):
    """n / 8 images of each class, taken in the order of the seed's shuffle."""
    order = subset(3_000, seed)
    return torch.cat([order[labelled_y[order] == c][:n // 8] for c in range(8)])


if __name__ == "__main__":
    print("encoder                 labels   random   balanced   (mean of 3 seeds)")
    for name, features in (("untrained", untrained), ("InfoNCE", contrastive),
                           ("VICReg", vicreg)):
        for n in (32, 104):
            scores = {"random": [], "balanced": []}
            for seed in SEEDS:
                train, test = features(n, seed)
                for kind, pick in (("random", subset(n, seed)), ("balanced", balanced(n, seed))):
                    scores[kind].append(linear_probe(train[pick], labelled_y[pick], test, test_y))
            r, b = (sum(v) / 3 for v in scores.values())
            print(f"{name:22s}  {n:6d}   {r:.3f}   {b:8.3f}")
