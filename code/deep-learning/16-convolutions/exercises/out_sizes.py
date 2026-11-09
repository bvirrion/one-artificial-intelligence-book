"""Exercise 1: output sides by the formula, each checked against F.conv2d."""
import torch
from conv_steps import load
from torch.nn import functional as F

out_size = load("s05_output_size", "\nagree = fail")["out_size"]
for n, k, stride, padding, dilation in ((32, 5, 1, 0, 1), (32, 5, 2, 2, 1), (32, 3, 1, 2, 2), (28, 7, 3, 3, 1),
                                        (9, 3, 2, 0, 3)):
    got = F.conv2d(torch.zeros(1, 1, n, n), torch.zeros(1, 1, k, k), stride=stride, padding=padding,
                   dilation=dilation).shape[-1]
    print(f"n {n:2d} k {k} stride {stride} padding {padding} dilation {dilation}: "
          f"formula {out_size(n, k, stride, padding, dilation):2d}, conv2d {got:2d}")
