"""Exercise 6: alignment and uniformity (Wang and Isola 2020) of the head's normalised outputs."""
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_views import augment, textures  # noqa: E402
from s02_matrix import encoder, head  # noqa: E402
from s04_train import codes, trained  # noqa: E402


def measures(f, h, x, g):
    one = F.normalize(codes(torch.nn.Sequential(f, h), augment(x, g)), dim=1)
    two = F.normalize(codes(torch.nn.Sequential(f, h), augment(x, g)), dim=1)
    alignment = ((one - two) ** 2).sum(1).mean().item()
    uniformity = torch.log(torch.exp(-2 * torch.pdist(one) ** 2).mean()).item()
    return alignment, uniformity


if __name__ == "__main__":
    x, _ = textures(1_000, seed=3)
    learned, h, _ = trained()
    collapsed, hc, _ = trained(loss="s12_collapse:positives_only", steps=300)
    print("                 alignment   uniformity")
    for name, f, g_ in (("untrained", encoder(), head()), ("contrastive", learned, h), ("collapsed", collapsed, hc)):
        a, u = measures(f, g_, x, torch.Generator().manual_seed(0))
        print(f"{name:14s} {a:11.3f}   {u:10.3f}")
