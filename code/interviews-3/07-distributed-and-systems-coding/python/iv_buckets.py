import torch


def bucketed_all_reduce(all_reduce, grads, cap_bytes):
    """Average the gradients in place, in flat buckets of at most cap_bytes, filled
    in reverse order, the order backward produces them. Returns the bucket count."""
    buckets, cur, size = [], [], 0
    for g in reversed(grads):
        nbytes = g.numel() * g.element_size()
        if cur and size + nbytes > cap_bytes:  # a tensor above the cap gets its own
            buckets.append(cur)
            cur, size = [], 0
        cur.append(g)
        size += nbytes
    if cur:
        buckets.append(cur)
    for bucket in buckets:
        flat = all_reduce(torch.cat([g.reshape(-1) for g in bucket]))
        pieces = flat.split([g.numel() for g in bucket])
        for g, piece in zip(bucket, pieces, strict=True):
            g.copy_(piece.view_as(g))  # write back into the .grad tensors
    return len(buckets)
