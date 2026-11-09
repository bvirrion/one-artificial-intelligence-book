import torch
from torch import nn


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, correction=0)
    return gamma * (x - mean) / torch.sqrt(var + eps) + beta


torch.manual_seed(0)
x = torch.randn(32, 5) * 3 + 2
layer = nn.LayerNorm(5)
with torch.no_grad():
    layer.weight.uniform_(0.5, 1.5)
    layer.bias.uniform_(-1, 1)
gap = (layer_norm(x, layer.weight, layer.bias) - layer(x)).abs().max().item()
print(f"largest difference from nn.LayerNorm: {gap:.1e}")
alone, together = layer(x[:1]), layer(x)[:1]
print("the first example alone and in its batch, same output:", torch.equal(alone, together))
print("every example has mean 0 before the gain:", layer_norm(x, 1, 0).mean(-1).abs().max().item() < 1e-6)
