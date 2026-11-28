import torch


def entropy_from_logits(logits):
    """H = -sum p log p per row, stable, and 0 for actions masked with -inf."""
    logp = torch.log_softmax(logits, dim=-1)
    p = logp.exp()
    # the masked log p is made finite before the product: where() still
    # differentiates the branch it does not select, and 0 * -inf is nan there
    return -(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum(-1)
