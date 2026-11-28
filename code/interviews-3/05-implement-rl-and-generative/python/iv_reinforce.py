import torch


def reinforce_grad(logits, rewards_of, n, generator, baseline):
    """A Monte Carlo estimate of d E[r] / d logits for a softmax policy over arms,
    from n pulls; baseline is subtracted from every reward (0 for none)."""
    logits = logits.detach().requires_grad_(True)
    probs = torch.softmax(logits, 0)
    a = torch.multinomial(probs.detach(), n, replacement=True, generator=generator)
    logp = torch.log_softmax(logits, 0)[a]
    loss = -((rewards_of[a] - baseline) * logp).mean()  # minimising ascends E[r]
    (g,) = torch.autograd.grad(loss, logits)
    return -g


def exact_grad(logits, rewards_of):
    """d/dz_i of sum_a pi_a r_a = pi_i (r_i - sum_a pi_a r_a)."""
    p = torch.softmax(logits, 0)
    return p * (rewards_of - (p * rewards_of).sum())
