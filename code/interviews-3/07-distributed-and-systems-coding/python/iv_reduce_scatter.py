import torch


def reduce_scatter(group, exchange, t):
    """Chunk `rank` of the sum over ranks of t, with the chunks torch.tensor_split
    cuts from the flattened tensor: any length, P - 1 rounds round the ring."""
    rank, world = group.rank, group.world
    right, left = (rank + 1) % world, (rank - 1) % world
    acc = [c.clone() for c in torch.tensor_split(t.reshape(-1), world)]
    for step in range(world - 1):
        out = (rank - step - 1) % world  # the partial sum this rank passes on
        into = (rank - step - 2) % world  # the one it adds its own values to
        acc[into] += exchange(group, right, acc[out], left, acc[into])
    return acc[rank]
