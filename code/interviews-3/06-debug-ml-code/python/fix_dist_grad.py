import torch


def contrastive(a, b, same, margin=1.0):
    """Contrastive loss: pull same pairs together, push the others past the margin."""
    sq = ((a - b) ** 2).sum(-1)
    dist = torch.sqrt(sq.clamp_min(1e-12))  # sqrt has an infinite slope at 0
    return torch.where(same, sq, torch.relu(margin - dist) ** 2).mean()
