"""Accidental hits: a row's own positive met again in the batch, as a 'negative'. Mask it."""
import torch
import torch.nn.functional as F
import ttkit as K


def masked(model, hist, y):
    logits = model.users(hist) @ model.items(y).T / K.TAU - K.LOGQ[y][None, :]
    same = (y[:, None] == y[None, :]) & ~torch.eye(len(y), dtype=torch.bool)
    return F.cross_entropy(logits.masked_fill(same, float("-inf")), torch.arange(len(y)))


for name, loss in (("logQ", K.in_batch_logq), ("logQ, own item masked", masked)):
    recall, head, tail, utility, _ = K.judge(K.fit(loss))
    print(f"{name:22s} recall at 50 {recall:.4f}, decile 1 {head:.3f}, deciles 2-10 {tail:.3f}")
