import torch


def collate(seqs, pad_id):
    """Batch token lists for an encoder classifier that reads position 0, where
    every sequence carries its [CLS] token."""
    T = max(len(s) for s in seqs)
    ids = torch.tensor([s + [pad_id] * (T - len(s)) for s in seqs])  # pad on the right
    return ids, ids != pad_id
