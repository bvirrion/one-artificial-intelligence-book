import torch


def doc_causal_mask(doc):
    """doc: (T,) document id of each token in a packed row. Boolean (T, T):
    query i may attend to key j when both are in one document and j <= i.
    Every row allows at least its own token, so no row is all False."""
    same = doc[:, None] == doc[None, :]
    i = torch.arange(len(doc))
    return same & (i[None, :] <= i[:, None])


def masked_attention(q, k, v, mask):
    s = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    return torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1) @ v
