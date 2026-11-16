import torch
from s04_network import PixelCNN


def dependencies(model, size=8, levels=17, trials=4, seed=0):
    """deps[i, j]: does output pixel i (raster order) change with input pixel j?

    Measured by gradients from random inputs, before any training.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(levels, (trials, 1, size, size), generator=g).float()
    x.requires_grad_(True)
    out = model(x)
    deps = torch.zeros(size * size, size * size, dtype=torch.bool)
    for i in range(size * size):
        (grad,) = torch.autograd.grad(out[:, :, i // size, i % size].sum(), x,
                                      retain_graph=True)
        deps[i] = grad.abs().sum(0).flatten() > 0
    return deps


def raster_violations(deps):
    """(output, input) pairs where an output reads itself or a later pixel."""
    return [(i, j) for i, j in deps.nonzero().tolist() if j >= i]


if __name__ == "__main__":
    for first in "AB":
        bad = raster_violations(dependencies(PixelCNN(first=first)))
        print(f"first mask {first}: {len(bad)} violations", bad[:3])
