"""The Kaiming factor for a leaky ReLU of slope a, and the a = sqrt(5) of PyTorch's Linear."""
import math

import torch
from torch import nn

print("      a   (1 + a^2) / 2   measured E[f(y)^2] / Var(y)   calculate_gain^2")
z = torch.randn(1_000_000, generator=torch.Generator().manual_seed(0))
for a in (0.0, 0.01, 0.2, 1.0, math.sqrt(5)):
    measured = nn.functional.leaky_relu(z, a).pow(2).mean().item() / z.var().item()
    gain = nn.init.calculate_gain("leaky_relu", a)
    print(f"{a:7.3f}   {(1 + a * a) / 2:13.4f}   {measured:27.4f}   {gain**2:16.4f}")
weight = torch.empty(1024, 1024)
torch.manual_seed(0)
nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
print(f"a = sqrt(5): n Var(w) = {1024 * weight.var().item():.4f}, largest |w| sqrt(n) = {weight.max().item() * 32:.4f}")
