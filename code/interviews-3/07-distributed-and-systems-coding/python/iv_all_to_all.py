import torch


def all_to_all(group, send, recv, exchange, chunks):
    """chunks[j], of shape (rows_j, d), goes to rank j; returns the chunks every
    rank sent here, by sender. Counts travel first, so each receive knows its size."""
    rank, world, d = group.rank, group.world, chunks[0].shape[1]
    out = [None] * world
    out[rank] = chunks[rank].clone()
    for k in range(1, world):
        to, frm = (rank + k) % world, (rank - k) % world
        count = torch.tensor([len(chunks[to])])
        n_in = int(exchange(group, to, count, frm, count))
        like = torch.empty(n_in, d, dtype=chunks[0].dtype)
        if len(chunks[to]) and n_in:
            out[frm] = exchange(group, to, chunks[to], frm, like)
        elif len(chunks[to]):
            send(group, to, chunks[to])
            out[frm] = like
        else:  # an empty payload is never sent: a zero-byte message has no body
            out[frm] = recv(group, frm, like) if n_in else like
    return out
