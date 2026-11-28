import math

import torch


def attention(q, k, v, real):
    """Encoder attention over padded rows; q, k, v (B, T, d); real (B, T) is True
    on real tokens. Padding must receive no attention."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~real[:, None, :], -1e9)  # mask key columns
    return torch.softmax(scores, dim=-1) @ v
