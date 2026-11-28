import torch


def attention(q, k, v):
    """Scaled dot-product attention, no mask; q, k, v (B, T, d)."""
    scores = q @ k.transpose(-2, -1)
    return torch.softmax(scores, dim=-1) @ v
