"""Exercise 3: at step 0 only the zero output map of a temporal block receives a gradient."""
import torch
from lab.videogen import TemporalBlock

torch.manual_seed(0)
block = TemporalBlock(32, heads=4)
h = torch.randn(16, 5, 32)
target = torch.randn(16, 5, 32)
((block(h, 8) - target) ** 2).mean().backward()
for name, p in block.named_parameters():
    print(f"{name:18} gradient norm {p.grad.norm():.2e}")
