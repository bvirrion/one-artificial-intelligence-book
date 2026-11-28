import torch


def contrastive(a, b, same, margin=1.0):
    """Contrastive loss: pull same pairs together, push the others past the margin."""
    dist = torch.sqrt(((a - b) ** 2).sum(-1))
    return torch.where(same, dist ** 2, torch.relu(margin - dist) ** 2).mean()
