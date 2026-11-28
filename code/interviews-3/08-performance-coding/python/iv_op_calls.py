import torch


def bag_means(table, ids, offsets):
    """Mean embedding of each bag: bag i holds ids[offsets[i]:offsets[i + 1]],
    the last bag runs to the end. One gather and one index_add for the whole
    batch, instead of a few small operators per bag."""
    n = len(offsets)
    lengths = torch.diff(offsets, append=torch.tensor([len(ids)]))
    bag = torch.repeat_interleave(torch.arange(n), lengths)
    sums = torch.zeros(n, table.shape[1]).index_add_(0, bag, table[ids])
    return sums / lengths.clamp(min=1)[:, None]


def bag_means_loop(table, ids, offsets):
    ends = offsets.tolist()[1:] + [len(ids)]
    zero = torch.zeros(table.shape[1])
    return torch.stack([table[ids[s:e]].mean(0) if e > s else zero
                        for s, e in zip(offsets.tolist(), ends, strict=True)])
