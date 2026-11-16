import torch
from lab.toy2d import modes_covered
from s01_true_score import RING
from s07_one_level import langevin
from s08_weights import TWO
from s09_levels import SIGMAS, train_ncsn


def annealed(model, x, g, sigmas=SIGMAS, steps=100, eps=0.02):
    """Langevin at each noise level in turn, largest first, with a step of eps * sigma^2."""
    with torch.no_grad():
        for sigma in sigmas.tolist():
            x = langevin(lambda y, s=sigma: model(y, s), x, eps * sigma ** 2, steps, g)
    return x


if __name__ == "__main__":
    g = torch.Generator().manual_seed(5)
    model = train_ncsn(TWO)
    start = 6 * torch.rand(4000, 2, generator=g) - 3
    smallest = SIGMAS[-1].item()
    with torch.no_grad():
        step = 0.02 * smallest ** 2 * 100  # 1,000 steps of the size used at sigma 0.5
        plain = langevin(lambda y: model(y, smallest), start, step, 1000, g)
    for name, x in (("plain Langevin, smallest level", plain),
                    ("annealed Langevin", annealed(model, start, g))):
        left = (x[:, 0] < 0).float().mean()
        print(f"two modes, {name:30s}: share on the left mode {left:.3f} (truth 0.800)")
    model = train_ncsn(RING)
    cover = modes_covered(annealed(model, start, g), RING.convolved(smallest))
    print(f"ring, annealed Langevin: modes {cover['modes']}, near a cluster"
          f" {cover['quality']:.3f}, counts {cover['counts']}")
