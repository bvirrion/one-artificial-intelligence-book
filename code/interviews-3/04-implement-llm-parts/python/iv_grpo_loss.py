import torch


def clipped_token_loss(logp, logp_old, adv, mask, clip=0.2, per_sequence=False):
    """Clipped surrogate loss on the tokens of sampled answers.
    logp, logp_old, mask: (B, T); adv: (B,), one advantage per answer.
    per_sequence: average within each answer first, then over answers; otherwise
    one mean over every real token of the batch."""
    ratio = (logp - logp_old).exp()
    a = adv[:, None]
    obj = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    m = mask.to(obj.dtype)
    if per_sequence:
        return -((obj * m).sum(1) / m.sum(1)).mean()
    return -(obj * m).sum() / m.sum()
