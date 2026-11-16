"""Exercise 7: one dequantisation draw per digit against a log-mean-exp over k draws."""
import math

import _path  # noqa: F401
import torch
from s09_dequant import LEVELS, bits_per_dim, digit_vectors
from s10_images import train_image_flow

flow = train_image_flow()
_, v = digit_vectors()
v = v.view(-1, 1, 8, 8)
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    draws = torch.stack([flow.log_prob((v + torch.rand(v.shape, generator=g)) / LEVELS)
                         for _ in range(64)])
for k in (1, 4, 16, 64):
    single = draws[:k].mean()
    pooled = (torch.logsumexp(draws[:k], 0) - math.log(k)).mean()
    print(f"k = {k:2d}: mean of draws {bits_per_dim(single):.4f},"
          f" log-mean-exp {bits_per_dim(pooled):.4f} bits per pixel")
