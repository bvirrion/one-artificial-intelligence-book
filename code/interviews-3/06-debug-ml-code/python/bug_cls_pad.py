import torch


def collate(seqs, pad_id):
    """Batch token lists for an encoder classifier that reads position 0, where
    every sequence carries its [CLS] token."""
    T = max(len(s) for s in seqs)
    ids = torch.tensor([[pad_id] * (T - len(s)) + s for s in seqs])
    return ids, ids != pad_id
