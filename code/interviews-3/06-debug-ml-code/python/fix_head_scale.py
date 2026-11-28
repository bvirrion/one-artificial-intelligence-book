import math

import torch


def multi_head(q, k, v, heads):
    """Multi-head attention without projections; q, k, v (B, T, D), D = heads * d."""
    B, T, D = q.shape

    def split(x):
        return x.view(B, T, heads, D // heads).transpose(1, 2)

    q, k, v = split(q), split(k), split(v)
    w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(D // heads), dim=-1)
    return (w @ v).transpose(1, 2).reshape(B, T, D)
