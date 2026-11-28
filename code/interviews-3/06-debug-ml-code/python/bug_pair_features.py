import torch


def pair_features(user, item):
    """One row per (user, item) pair: user (B, D) beside item (B, D) -> (B, 2 D)."""
    both = torch.cat([user, item], dim=0)
    return both.reshape(user.shape[0], -1)
