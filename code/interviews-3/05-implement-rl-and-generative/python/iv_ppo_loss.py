import torch


def ppo_loss(logits, actions, logp_old, adv, returns, values, mask,
             clip=0.2, value_coef=0.5, entropy_coef=0.01):
    """Clipped policy loss + value loss - entropy bonus, each a mean over the
    positions where mask is 1 (steps after an episode ended are 0)."""
    m = mask.float()

    def mean(x):
        return (x * m).sum() / m.sum()

    logp_all = torch.log_softmax(logits, -1)
    logp = logp_all.gather(-1, actions[..., None])[..., 0]
    ratio = torch.exp(logp - logp_old)
    surr = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    entropy = -(logp_all.exp() * logp_all).sum(-1)
    return (-mean(surr) + value_coef * mean((values - returns) ** 2)
            - entropy_coef * mean(entropy))
