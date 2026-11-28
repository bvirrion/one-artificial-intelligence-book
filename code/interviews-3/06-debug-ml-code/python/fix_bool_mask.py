import math

import torch


def causal_attention(q, k, v):
    """Single-head causal attention; q, k, v (B, T, d)."""
    T, d = q.shape[-2], q.shape[-1]
    allowed = torch.tril(torch.ones(T, T, dtype=torch.bool))
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    scores = scores.masked_fill(~allowed, float("-inf"))  # select, never add
    return torch.softmax(scores, dim=-1) @ v
