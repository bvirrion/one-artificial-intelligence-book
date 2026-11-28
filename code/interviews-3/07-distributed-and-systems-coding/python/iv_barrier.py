import torch


def barrier(group, exchange):
    """Return only once every rank has entered. Round k sends to rank + 2^k and
    receives from rank - 2^k: ceil(log2 P) rounds, for any number of ranks."""
    rank, world = group.rank, group.world
    token, k, rounds = torch.zeros(1), 1, 0
    while k < world:
        exchange(group, (rank + k) % world, token, (rank - k) % world, token)
        k, rounds = 2 * k, rounds + 1
    return rounds
