"""Ch. 6's labels for the probe comparison, per position of the windows that
dictionary.activations draws: the domain of the text, and whether the position follows an odd
number of $ signs in its window (inside an inline formula, if the window began outside one).
Chapter-local, not lab.

    labels(tok, ids, split, windows, seed) -> (quant (n,), formula (n,)), 0 or 1 each
"""
import torch
from lab.corpus import load_corpus


def labels(tok, ids, split, windows, seed):
    corpus = load_corpus("base")
    data = corpus.train if split == "train" else corpus.val
    g, T, starts = torch.Generator().manual_seed(seed), ids.shape[1], []
    for left in range(windows, 0, -16):  # lab.interp.collect's draws, one per 16 windows
        starts.append(torch.randint(len(data) - T - 1, (min(16, left),), generator=g))
    spans = sorted((s for s in corpus.domains if s.split == split), key=lambda s: s.start)
    first = torch.tensor([s.start for s in spans])
    position = (torch.cat(starts)[:, None] + torch.arange(T)).flatten()
    where = torch.searchsorted(first, position, right=True) - 1
    quant = torch.tensor([spans[i].domain == "quant" for i in where.tolist()]).long()
    text = [[tok.decode([t]) for t in row] for row in ids.tolist()]
    dollars = torch.tensor([[piece.count("$") for piece in row] for row in text])
    formula = (dollars.cumsum(1) % 2 == 1).flatten().long()
    return quant, formula
