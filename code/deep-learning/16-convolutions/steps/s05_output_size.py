import itertools

import torch
from torch.nn import functional as F


def out_size(n, k, stride=1, padding=0, dilation=1):
    """Output side of a convolution over a side of n pixels."""
    return (n + 2 * padding - dilation * (k - 1) - 1) // stride + 1


agree = fail = 0
grid = itertools.product(range(4, 13), (1, 2, 3, 5), (1, 2, 3), (0, 1, 2), (1, 2, 3))
for n, k, stride, padding, dilation in grid:
    x, w = torch.zeros(1, 1, n, n), torch.zeros(1, 1, k, k)
    expected = out_size(n, k, stride, padding, dilation)
    try:
        got = F.conv2d(x, w, stride=stride, padding=padding, dilation=dilation).shape[-1]
    except RuntimeError:
        got = None
    if expected < 1:
        fail += got is None
    else:
        agree += got == expected
print(f"{agree} shapes agree with the formula; {fail} kernels too big for the image raise")
print(" n  k  stride  padding  dilation  ->  out")
cases = ((3, 1, 0, 1), (3, 1, 1, 1), (3, 2, 1, 1), (3, 1, 2, 2), (5, 1, 2, 1), (2, 2, 0, 1))
for k, stride, padding, dilation in cases:
    side = out_size(28, k, stride, padding, dilation)
    print(f"28  {k}  {stride:6d}  {padding:7d}  {dilation:8d}  -> {side:4d}")
