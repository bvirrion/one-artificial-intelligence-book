import torch


@torch.no_grad()
def greedy(model, ids, n, stop, pad):
    """Append up to n greedy tokens to each row of ids (B, T0). A row that writes
    `stop` is finished: it gets `pad` from then on. Stops early when all are done."""
    done = torch.zeros(len(ids), dtype=torch.bool)
    for _ in range(n):
        nxt = model(ids)[:, -1].argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
        done |= nxt == stop
        if done.all():
            break
    return ids
