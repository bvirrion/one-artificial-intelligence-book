"""Batch norm normalises with the biased variance and stores the unbiased one."""
import torch
from torch import nn

x = torch.tensor([[1.0], [2.0], [4.0], [7.0]])
layer = nn.BatchNorm1d(1, momentum=1.0, affine=False)
out = layer(x)
print("biased variance (divide by 4):", x.var(correction=0).item())
print("unbiased (divide by 3):", x.var(correction=1).item())
print("running_var after one step with momentum 1:", layer.running_var.item())
print("output std (divide by 4):", round(out.std(correction=0).item(), 4))
