import torch
from torch import nn

torch.manual_seed(0)
x = torch.rand(1, 1, 28, 28)  # generated: random pixels, not a photograph


def gap_per_column(layer, dx):
    """|layer(shifted x) - shifted layer(x)|, largest per column, for a circular shift."""
    with torch.no_grad():
        a, b = layer(torch.roll(x, dx, dims=3)), torch.roll(layer(x), dx, dims=3)
    return (a - b).abs().amax(dim=(0, 1, 2))


for mode in ("circular", "zeros"):
    torch.manual_seed(1)
    conv = nn.Conv2d(1, 8, kernel_size=3, padding=1, padding_mode=mode)
    gap = gap_per_column(conv, 3)
    off = (gap > 0).nonzero().flatten().tolist()
    print(f"padding {mode:8s}  largest gap {gap.max():.1e}   columns that differ: {off}")

torch.manual_seed(1)
conv = nn.Conv2d(1, 8, kernel_size=3, padding=1, padding_mode="circular")
pool = nn.Sequential(conv, nn.MaxPool2d(2))


def nearest_copy(layer, dx):
    """How far layer(x shifted by dx) is from the closest circular shift of layer(x)."""
    with torch.no_grad():
        moved, base = layer(torch.roll(x, dx, dims=3)), layer(x)
        width = base.shape[-1]
        gaps = [(moved - torch.roll(base, s, dims=3)).abs().max() for s in range(width)]
        return min(gaps).item()


def average_gap(layer, dx):
    """How far the mean of each feature map over its positions moves when x shifts by dx."""
    with torch.no_grad():
        moved, base = layer(torch.roll(x, dx, dims=3)), layer(x)
        return (moved.mean(dim=(2, 3)) - base.mean(dim=(2, 3))).abs().max().item()


for dx in (1, 2, 3, 4):
    print(f"shift {dx}:  pooled map off by {nearest_copy(pool, dx):.2f}"
          f"   average of the convolution off by {average_gap(conv, dx):.0e}"
          f"   average of the pooled map off by {average_gap(pool, dx):.3f}")
