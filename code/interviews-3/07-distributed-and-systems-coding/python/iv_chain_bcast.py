import torch


def chain_broadcast(group, send, recv, t, pieces):
    """Rank 0's tensor on every rank, passed down the chain 0 -> 1 -> ... in
    `pieces` parts, so that rank r forwards part i while part i + 1 arrives."""
    rank, world = group.rank, group.world
    parts = list(torch.tensor_split(t.reshape(-1).clone(), pieces))
    for i, part in enumerate(parts):
        if rank > 0:
            parts[i] = recv(group, rank - 1, part)  # receive before forwarding
        if rank < world - 1:
            send(group, rank + 1, parts[i])
    return torch.cat(parts).reshape(t.shape)
