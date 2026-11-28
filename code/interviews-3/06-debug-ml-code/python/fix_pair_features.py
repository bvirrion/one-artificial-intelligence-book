import torch


def pair_features(user, item):
    """One row per (user, item) pair: user (B, D) beside item (B, D) -> (B, 2 D)."""
    return torch.cat([user, item], dim=1)  # row b stays pair b
