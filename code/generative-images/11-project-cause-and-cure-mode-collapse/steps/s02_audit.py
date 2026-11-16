import torch
from s01_acceptance import GRID, SEEDS, audit


def veegan_modes(x, radius=3.0):
    """The older count: a mode is recovered if one high-quality sample lands near it."""
    d = torch.cdist(x.double(), GRID.means)
    dist, nearest = d.min(dim=1)
    return len(set(nearest[dist <= radius * GRID.stds[nearest]].tolist()))


def collapsed(n, g, keep=6, stray=0.03):
    """A planted model: samples on `keep` modes, a share `stray` uniform on the square."""
    x, k = GRID.sample_labelled(5 * n, g)  # about 6 in 25 of them on the kept modes
    x = x[k < keep][: int(n * (1 - stray))]
    return torch.cat([x, 5 * torch.rand(n - len(x), 2, generator=g) - 2.5])


def show(x):
    modes, quality = audit(x)
    return f"{modes} modes, quality {quality:.3f}"


if __name__ == "__main__":
    for seed in SEEDS:
        g = torch.Generator().manual_seed(seed)
        print(f"seed {seed}: true samples", show(GRID.sample(2500, g)))
    g = torch.Generator().manual_seed(0)
    blurred = GRID.sample(2500, g) + 0.1 * torch.randn(2500, 2, generator=g)
    print("blurred by 0.1:", show(blurred))
    x = collapsed(2500, g)
    print("planted collapse:", show(x) + f"; one-sample rule: {veegan_modes(x)} modes")
