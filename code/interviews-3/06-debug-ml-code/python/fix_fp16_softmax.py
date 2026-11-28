import torch


def softmax_half(x):
    """Softmax of float16 logits along the last axis, kept in float16 to save memory."""
    e = torch.exp(x - x.max(-1, keepdim=True).values)  # exponents <= 0
    return e / e.sum(-1, keepdim=True)
