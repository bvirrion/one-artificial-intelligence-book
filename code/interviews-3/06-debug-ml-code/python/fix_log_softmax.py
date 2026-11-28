import torch


def nll(logits, labels):
    """Mean negative log-likelihood of the labels under softmax(logits)."""
    logp = torch.log_softmax(logits, dim=-1)  # z - logsumexp(z): never log(0)
    return -logp.gather(-1, labels[:, None]).mean()
