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
