import torch.nn.functional as F


def lm_loss(logits, targets):
    """Next-token loss; logits (B, T, V), targets (B, T)."""
    B, T, V = logits.shape
    return F.cross_entropy(logits.reshape(B * T, V), targets.t().reshape(-1))
