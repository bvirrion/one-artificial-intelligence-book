import math

import torch
from s01_sequence import LEVELS, digits


def fit_independent(train, alpha=1.0):
    """One categorical per pixel, counted with a pseudo-count: (64, LEVELS) probabilities."""
    flat = train.flatten(1)
    counts = torch.zeros(flat.shape[1], LEVELS)
    counts.scatter_add_(1, flat.T, torch.ones_like(flat.T, dtype=torch.float))
    return (counts + alpha) / (counts + alpha).sum(1, keepdim=True)


def bits_per_dim(probs, x):
    """Average -log2 p(pixel) over every pixel of x."""
    flat = x.flatten(1)
    p = probs[torch.arange(flat.shape[1]), flat]
    return (-p.log2()).mean().item()


if __name__ == "__main__":
    train, _, test, _ = digits()
    probs = fit_independent(train)
    print(f"independent pixels: train {bits_per_dim(probs, train):.3f}, "
          f"test {bits_per_dim(probs, test):.3f} bits per pixel")
    print(f"uniform over {LEVELS} levels: {math.log2(LEVELS):.3f} bits per pixel")
    g = torch.Generator().manual_seed(0)
    sample = torch.multinomial(probs, 1, generator=g).view(8, 8)
    print("one sample:")
    for row in sample:
        print("  " + " ".join(f"{int(v):2d}" for v in row))
