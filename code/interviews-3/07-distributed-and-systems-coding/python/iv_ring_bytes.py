def chunk_sizes(n, world):
    """Element counts of torch.tensor_split for n elements in `world` chunks."""
    q, r = divmod(n, world)
    return [q + 1 if i < r else q for i in range(world)]


def ring_all_reduce_bytes(n, world, rank, itemsize=4):
    """Bytes that `rank` sends in a ring all-reduce of n elements."""
    size = chunk_sizes(n, world)
    sent = 0
    for step in range(world - 1):
        sent += size[(rank - step - 1) % world]  # reduce-scatter: a partial sum
        sent += size[(rank - step) % world]  # all-gather: a finished chunk
    return sent * itemsize
