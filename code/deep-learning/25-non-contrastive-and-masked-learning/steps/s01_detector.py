import sys
from pathlib import Path

CHAPTER_24 = Path(__file__).resolve().parents[2] / "24-contrastive-learning" / "steps"
sys.path.append(str(CHAPTER_24))

import torch  # noqa: E402
from s01_views import textures  # noqa: E402
from s02_matrix import encoder, head  # noqa: E402
from torch.nn import functional as F  # noqa: E402


def negative_cosine(p, z):
    """The loss with no negatives: minus the cosine of each prediction with its target."""
    return -(F.normalize(p, dim=1) * F.normalize(z, dim=1)).sum(1).mean()


def spread(z):
    """The collapse detector: normalise each row, then average the columns' spreads."""
    return F.normalize(z, dim=1).std(0).mean().item()


if __name__ == "__main__":
    n, d, g = 1_000, 64, torch.Generator().manual_seed(0)
    noise = torch.randn(n, d, generator=g)
    constant = torch.ones(n, d)
    print(f"a constant output, two views: loss {negative_cosine(constant, constant):.3f}")
    planted = {"isotropic": noise, "constant": constant,
               "one direction, noise 0.1": 1 + 0.1 * noise,
               "4 of 64 directions": torch.cat([noise[:, :4], torch.zeros(n, d - 4)], 1)}
    with torch.no_grad():
        planted["chapter 24, untrained"] = head()(encoder()(textures(n, seed=1)[0]))
    print(f"spread of an isotropic cloud, 1/sqrt(d) = {d ** -0.5:.3f}")
    for name, z in planted.items():
        print(f"{name:26s} spread {spread(z):.4f}")
