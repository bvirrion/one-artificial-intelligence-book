"""The validation score cut into slices: every token's loss as full_loss reads it, the
target ids and positions beside it, the training frequency rank of each id, and the loss at
the start of each validation document."""
import torch
import torch.nn.functional as F

BUCKETS = {"16 most common": (0, 16), "17th to 128th": (16, 128), "the rest": (128, 528)}


@torch.no_grad()
def token_losses(model, data, batch_size=32):
    """(loss, target, position in window) for every token, windows of T side by side."""
    T = model.cfg.block_size
    n = (len(data) - 1) // T
    x, y = data[: n * T].view(n, T), data[1 : n * T + 1].view(n, T)
    losses = torch.cat([F.cross_entropy(model(x[i : i + batch_size]).flatten(0, 1),
                                        y[i : i + batch_size].flatten(), reduction="none")
                        for i in range(0, n, batch_size)])
    return losses, y.flatten(), torch.arange(T).repeat(n)


def ranks(train):
    """Each id's rank by count in the training tokens, 0 for the most common."""
    order = torch.bincount(train, minlength=528).argsort(descending=True, stable=True)
    rank = torch.empty(528, dtype=torch.long)
    rank[order] = torch.arange(528)
    return rank


def by_bucket(losses, targets, rank):
    """Mean loss and share of tokens in each frequency bucket."""
    out = {}
    for name, (lo, hi) in BUCKETS.items():
        mask = (rank[targets] >= lo) & (rank[targets] < hi)
        out[name] = (losses[mask].mean().item(), mask.float().mean().item())
    return out


@torch.no_grad()
def document_starts(model, corpus, first=10):
    """Mean loss on the first `first` predictions of each validation document, and on the
    rest of that first window."""
    T = model.cfg.block_size
    spans = [s for s in corpus.domains if s.split == "val" and s.end - s.start > T]
    x = torch.stack([corpus.val[s.start : s.start + T] for s in spans])
    y = torch.stack([corpus.val[s.start + 1 : s.start + T + 1] for s in spans])
    losses = F.cross_entropy(model(x).transpose(1, 2), y, reduction="none")
    return losses[:, :first].mean().item(), losses[:, first:].mean().item(), len(spans)
