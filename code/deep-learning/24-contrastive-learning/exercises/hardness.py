"""Exercise 8: where InfoNCE puts its weight among the negatives, at each temperature."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_views import augment, textures  # noqa: E402
from s02_matrix import similarities  # noqa: E402
from s04_train import codes, trained  # noqa: E402

if __name__ == "__main__":
    x, _ = textures(128, seed=3)
    n = 128
    partner = torch.cat([torch.arange(n, 2 * n), torch.arange(n)])
    print("temperature   weight on the 5 hardest of 254 negatives   partner's softmax")
    for t in (0.05, 0.2, 1.0, 5.0):
        f, h, _ = trained(temperature=t)
        g = torch.Generator().manual_seed(0)
        z = codes(torch.nn.Sequential(f, h), torch.cat([augment(x, g), augment(x, g)]))
        s = similarities(z) / t
        s.fill_diagonal_(-torch.inf)
        p = torch.softmax(s, dim=1)
        own = p[torch.arange(2 * n), partner]
        p[torch.arange(2 * n), partner] = 0
        hardest = p.topk(5, dim=1).values.sum(1) / p.sum(1)
        print(f"{t:11}   {hardest.mean():40.3f}   {own.mean():17.3f}")
