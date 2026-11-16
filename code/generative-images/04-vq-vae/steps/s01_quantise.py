import torch
from lab.toy2d import sample


def quantise(z, codebook):
    """Each row of z replaced by its nearest codebook row, with the chosen indices."""
    idx = torch.cdist(z, codebook).argmin(1)
    return codebook[idx], idx


def lloyd(z, codebook, steps):
    """k-means: move each code to the mean of the points it wins; a code that wins none stays."""
    codebook = codebook.clone()
    for _ in range(steps):
        _, idx = quantise(z, codebook)
        for k in idx.unique():
            codebook[k] = z[idx == k].mean(0)
    return codebook


def report(name, z, codebook):
    q, idx = quantise(z, codebook)
    counts = torch.bincount(idx, minlength=len(codebook))
    print(f"{name:14s} error {((z - q) ** 2).sum(1).mean():.3f}  points per code",
          " ".join(f"{c:4d}" for c in counts.tolist()))


if __name__ == "__main__":
    z = sample("ring8", 2000, torch.Generator().manual_seed(0)).float()
    start = torch.randn(8, 2, generator=torch.Generator().manual_seed(1))
    report("random codes", z, start)
    report("after k-means", z, lloyd(z, start, 20))
