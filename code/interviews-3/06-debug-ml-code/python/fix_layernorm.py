import torch


def layer_norm(x, weight, bias, eps=1e-5):
    """LayerNorm over the last axis, to replace nn.LayerNorm in an export."""
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)  # divide by n, as nn.LayerNorm does
    return (x - mu) / torch.sqrt(var + eps) * weight + bias
