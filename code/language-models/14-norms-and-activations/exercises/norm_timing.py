"""Exercise 5: LayerNorm, the lab RMSNorm and PyTorch's own, forward and backward, on the base model's activations."""
import time

import torch
from lab.modern import RMSNorm
from torch import nn

torch.manual_seed(0)
x = torch.randn(8, 128, 128, requires_grad=True)
for trial in range(3):
    for name, norm in (("LayerNorm", nn.LayerNorm(128)), ("RMSNorm", RMSNorm(128)), ("nn.RMSNorm", nn.RMSNorm(128))):
        times = []
        for _ in range(200):
            start = time.perf_counter()
            norm(x).sum().backward()
            times.append(time.perf_counter() - start)
        print(f"laptop, trial {trial}, {name:10s}: median {1e6 * sorted(times)[100]:.0f} microseconds")
