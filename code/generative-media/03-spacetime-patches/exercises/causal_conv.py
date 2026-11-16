"""Exercise 8: a 3D convolution causal in time, checked by perturbing a later frame."""
import torch
import torch.nn.functional as F
from torch import nn


class CausalConv3d(nn.Conv3d):
    """Kernel (3, 3, 3); time is padded by 2 on the past side only, space by 1 on both."""

    def __init__(self, cin, cout):
        super().__init__(cin, cout, 3, padding=(0, 1, 1))

    def forward(self, x):  # x: (B, C, F, H, W)
        return super().forward(F.pad(x, (0, 0, 0, 0, 2, 0)))


torch.manual_seed(0)
x = torch.randn(1, 3, 8, 16, 16)
y = x.clone()
y[:, :, 5] += torch.randn(3, 16, 16)
for name, conv in (("ordinary", nn.Conv3d(3, 8, 3, padding=1)), ("causal", CausalConv3d(3, 8))):
    with torch.no_grad():
        change = (conv(y) - conv(x)).abs().amax(dim=(0, 1, 3, 4))
    print(f"{name:>8}: change per output frame", " ".join(f"{c:.2f}" for c in change.tolist()))
