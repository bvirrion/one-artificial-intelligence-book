import math

import torch
from s01_views import augment, textures
from s02_matrix import encoder, head, similarities
from torch.nn import functional as F


def info_nce(z, temperature=0.2):
    """Rows i and i + N of z are two views of image i; each row must pick out its partner."""
    n = z.shape[0] // 2
    logits = similarities(z) / temperature
    logits = logits.masked_fill(torch.eye(2 * n, dtype=torch.bool), -torch.inf)  # not itself
    partner = torch.cat([torch.arange(n, 2 * n), torch.arange(n)])
    return F.cross_entropy(logits, partner)


def info_nce_by_hand(z, temperature=0.2):
    """The same loss, one row at a time, written as the formula."""
    n, s = z.shape[0] // 2, similarities(z) / temperature
    total = 0.0
    for i in range(2 * n):
        j = (i + n) % (2 * n)
        others = sum(math.exp(s[i, k]) for k in range(2 * n) if k != i)
        total += -math.log(math.exp(s[i, j]) / others)
    return total / (2 * n)


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    z = torch.randn(8, 64, generator=g)
    print(f"8 random rows: {info_nce(z).item():.6f}, by hand {info_nce_by_hand(z):.6f}")
    x, _ = textures(128, seed=0)
    views = torch.cat([augment(x, g), augment(x, g)])
    with torch.no_grad():
        start = info_nce(head()(encoder()(views))).item()
    print(f"N = 128, untrained network: {start:.4f}   ln(2N - 1) = {math.log(255):.4f}")
    for t in (0.05, 0.2, 1.0):
        z = torch.randn(256, 64, generator=g)
        print(f"temperature {t:4}: 256 random rows {info_nce(z, t):.4f}")
