import torch
from lab.images import load_fashion
from s08_dcgan import Z, generator, trained
from torch import nn


def resize_generator(seed=0):
    """The same generator with each transposed convolution replaced by upsample + 3x3 conv."""
    G = generator(kernel=4, seed=seed)
    for i in (4, 7):
        conv = G[i]
        G[i] = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                             nn.Conv2d(conv.in_channels, conv.out_channels, 3, padding=1))
    return G


def pattern(images):
    """Mean |pixel - mean of its 4 neighbours| in each phase of a 2 x 2 grid: largest over
    smallest. 1 means no checkerboard."""
    x = images[:, 0]
    centre = x[:, 1:-1, 1:-1]
    around = (x[:, :-2, 1:-1] + x[:, 2:, 1:-1] + x[:, 1:-1, :-2] + x[:, 1:-1, 2:]) / 4
    r = (centre - around).abs()
    phases = torch.stack([r[:, i::2, j::2].mean() for i in (0, 1) for j in (0, 1)])
    return (phases.max() / phases.min()).item()


if __name__ == "__main__":
    z = torch.randn(500, Z, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        for name, make in (("kernel 3, stride 2", lambda s: generator(3, s)),
                           ("kernel 4, stride 2", lambda s: generator(4, s)),
                           ("resize + conv", resize_generator)):
            ratios = " ".join(f"{pattern(make(seed)(z)):.3f}" for seed in range(3))
            print(f"untrained, {name:18s}: pattern {ratios}  (three seeds)")
        print(f"trained DCGAN (kernel 4)     : pattern {pattern(trained()[0](z)):.3f}")
    print(f"test images                  : pattern {pattern(load_fashion()[2][:500]):.3f}")
