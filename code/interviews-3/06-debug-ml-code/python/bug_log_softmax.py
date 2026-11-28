import torch


def nll(logits, labels):
    """Mean negative log-likelihood of the labels under softmax(logits)."""
    logp = torch.log(torch.softmax(logits, dim=-1))
    return -logp.gather(-1, labels[:, None]).mean()
