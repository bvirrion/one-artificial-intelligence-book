import torch


def softmax_half(x):
    """Softmax of float16 logits along the last axis, kept in float16 to save memory."""
    e = torch.exp(x)
    return e / e.sum(-1, keepdim=True)
