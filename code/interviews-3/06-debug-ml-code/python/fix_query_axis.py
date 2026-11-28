import math

import torch


def attention(q, k, v):
    """Attention without a mask; q (B, Tq, d), k and v (B, Tk, d)."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # (B, Tq, Tk)
    return torch.softmax(scores, dim=-1) @ v  # each query's weights over the keys
