import torch
from torch import nn


def batch_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=0)
    var = x.var(dim=0, correction=0)
    return gamma * (x - mean) / torch.sqrt(var + eps) + beta


torch.manual_seed(0)
x = torch.randn(32, 5) * 3 + 2
layer = nn.BatchNorm1d(5)
with torch.no_grad():
    layer.weight.uniform_(0.5, 1.5)
    layer.bias.uniform_(-1, 1)
ours, theirs = batch_norm(x, layer.weight, layer.bias), layer(x)
print("largest difference from nn.BatchNorm1d:", f"{(ours - theirs).abs().max().item():.1e}")
plain = batch_norm(x, torch.ones(5), torch.zeros(5))
print("each feature after normalising: mean", plain.mean(0).abs().max().item() < 1e-6,
      " std", plain.std(0, correction=0).round(decimals=4).tolist())
