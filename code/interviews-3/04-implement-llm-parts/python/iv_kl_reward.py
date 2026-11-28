import torch


def token_rewards(score, logp, logp_ref, mask, beta=0.05):
    """Per-token rewards of RLHF with a KL penalty: -beta * (log p - log p_ref) on
    every answer token, and the reward model's score added at the last real one.
    score: (B,); logp, logp_ref, mask: (B, T) over the answer tokens."""
    r = -beta * (logp - logp_ref) * mask
    last = mask.shape[1] - 1 - mask.flip(1).int().argmax(1)
    r[torch.arange(len(score)), last] += score
    return r
