import torch


def ring_all_reduce(group, exchange, t, members):
    """Sum of t over the ranks in `members`, this rank among them, by ring."""
    i, m = members.index(group.rank), len(members)
    right, left = members[(i + 1) % m], members[(i - 1) % m]
    acc = [c.clone() for c in torch.tensor_split(t.reshape(-1), m)]
    for s in range(m - 1):
        a, b = (i - s - 1) % m, (i - s - 2) % m
        acc[b] += exchange(group, right, acc[a], left, acc[b])
    for s in range(m - 1):
        a, b = (i - s) % m, (i - s - 1) % m
        acc[b] = exchange(group, right, acc[a], left, acc[b])
    return torch.cat(acc).reshape(t.shape)


def hierarchical_all_reduce(group, send, recv, exchange, t, per_node):
    """Sum over all ranks: reduce to each node's first rank, ring between those
    leaders only, then send the result back inside the node."""
    rank = group.rank
    leader = rank - rank % per_node
    if rank != leader:
        send(group, leader, t)
        return recv(group, leader, t)
    total = t.clone()
    for r in range(leader + 1, leader + per_node):
        total += recv(group, r, t)  # in rank order: the same sum on every run
    leaders = list(range(0, group.world, per_node))
    total = ring_all_reduce(group, exchange, total, leaders)
    for r in range(leader + 1, leader + per_node):
        send(group, r, total)
    return total
