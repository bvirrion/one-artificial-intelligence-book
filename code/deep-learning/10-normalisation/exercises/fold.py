"""Fold a batch norm into the linear layer before it, for inference."""
import torch
from torch import nn

torch.manual_seed(0)
linear, norm = nn.Linear(6, 4), nn.BatchNorm1d(4)
for _ in range(20):
    norm(linear(torch.randn(32, 6) * 2 + 1))
with torch.no_grad():
    norm.weight.uniform_(0.5, 1.5)
    norm.bias.uniform_(-1, 1)
norm.eval()
scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
folded = nn.Linear(6, 4)
with torch.no_grad():
    folded.weight.copy_(linear.weight * scale[:, None])
    folded.bias.copy_((linear.bias - norm.running_mean) * scale + norm.bias)
x = torch.randn(10, 6)
with torch.no_grad():
    print(f"largest difference, folded against linear then norm: {(folded(x) - norm(linear(x))).abs().max():.1e}")
