"""Learnt upsampling by a transposed convolution, untrained: how many input cells reach each
output pixel, and the pattern a constant input leaves."""
import numpy as np
import torch
from torch import nn

for kernel, stride, padding in [(16, 8, 4), (12, 8, 2), (3, 2, 1)]:
    up = nn.ConvTranspose2d(1, 1, kernel, stride=stride, padding=padding, bias=False)
    nn.init.ones_(up.weight)                                   # count the contributions
    with torch.no_grad():
        out = up(torch.ones(1, 1, 8, 8))[0, 0].numpy()
    inner = out[stride:-stride, stride:-stride]
    print(f"kernel {kernel}, stride {stride}: contributions per pixel from {inner.min():.0f}"
          f" to {inner.max():.0f}")
    if kernel == 12:
        for row in inner[:8, :8]:
            print("  " + " ".join(f"{v:.0f}" for v in row))

torch.manual_seed(0)
up = nn.ConvTranspose2d(1, 1, 3, stride=2, padding=1, output_padding=1, bias=False)
with torch.no_grad():
    out = up(torch.ones(1, 1, 8, 8))[0, 0].numpy()
print("random 3 x 3 kernel, stride 2, on a constant input: rows 4 to 7, columns 4 to 11")
for row in out[4:8, 4:12]:
    print("  " + " ".join(f"{v:+.2f}" for v in row))
print(f"spread across the inner pixels: {np.ptp(out[2:-2, 2:-2]):.2f}")
