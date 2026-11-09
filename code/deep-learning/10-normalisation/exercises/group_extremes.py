"""Group norm at its two extremes: one group is layer norm, one group per channel is instance norm."""
import torch
from torch import nn

torch.manual_seed(0)
x = torch.randn(4, 6, 10) * 3 + 1
one_group = nn.GroupNorm(1, 6, affine=False)(x)
layer = nn.LayerNorm([6, 10], elementwise_affine=False)(x)
per_channel = nn.GroupNorm(6, 6, affine=False)(x)
instance = nn.InstanceNorm1d(6)(x)
print(f"GroupNorm(1, 6) against LayerNorm over (6, 10): {(one_group - layer).abs().max().item():.1e}")
print(f"GroupNorm(6, 6) against InstanceNorm1d: {(per_channel - instance).abs().max().item():.1e}")
