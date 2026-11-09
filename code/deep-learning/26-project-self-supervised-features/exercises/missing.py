"""Exercise 1: how often a random subset of n labels misses a class entirely."""
import itertools
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_design import labelled_y  # noqa: E402


def exact(sizes, n, total=3_000):
    """Inclusion-exclusion over every set of classes that could all be missing."""
    return sum((-1) ** (len(s) + 1) * math.comb(total - sum(s), n) / math.comb(total, n)
               for r in range(1, len(sizes) + 1) for s in itertools.combinations(sizes, r))


if __name__ == "__main__":
    sizes = torch.bincount(labelled_y, minlength=8).tolist()
    print(f"labelled images per class: {sizes}")
    g = torch.Generator().manual_seed(0)
    print("   n   a class missing: simulated   exact   first term alone")
    for n in (10, 20, 30, 50, 100):
        draws = (torch.randperm(3_000, generator=g)[:n] for _ in range(10_000))
        missing = sum(int(torch.bincount(labelled_y[d], minlength=8).min() == 0) for d in draws)
        first = sum(math.comb(3_000 - k, n) / math.comb(3_000, n) for k in sizes)
        print(f"{n:4d}   {missing / 10_000:25.4f}   {exact(sizes, n):.4f}   {first:.4f}")
