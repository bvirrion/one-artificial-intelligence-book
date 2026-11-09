"""Exercise 3: how often a view has almost no pattern left, and which images it comes from."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_views import augment, recolour, textures  # noqa: E402

if __name__ == "__main__":
    x, _ = textures(10_000, seed=0, noise=0.0)
    g = torch.Generator().manual_seed(0)
    spread = x.std((1, 2, 3))
    for name, views in (("recolour", recolour(x, g)), ("augment", augment(x, g))):
        blank = views.std((1, 2, 3)) / spread < 0.1
        grey = (views.std(1) < 1e-6).flatten(1).all(1)
        print(f"{name:9s} views with under a tenth of their image's spread: {blank.float().mean():.2%},"
              f" of which grey {(blank & grey).float().sum() / blank.float().sum():.1%}")
    grey = x.mean(1, keepdim=True).std((1, 2, 3)) / spread
    print(f"images whose grey version has under a tenth of their spread: {(grey < 0.1).float().mean():.2%}")
