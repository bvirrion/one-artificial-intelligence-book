"""Masked diffusion for discrete tokens (Book 12 ch. 17): absorbing-state noise with the linear
schedule, each token replaced by the mask independently with probability t at time t; the
continuous-time bound as a weighted masked cross-entropy (Sahoo et al. 2024; Shi et al. 2024);
and the ancestral sampler. The model maps (B, L) long to logits (B, L, V), mask id included."""
import torch
import torch.nn.functional as F


def _logits(model, z, mask_id):
    """The model's logits with the mask itself made impossible as an output."""
    logits = model(z).clone()
    logits[..., mask_id] = float("-inf")
    return logits


def mask_forward(x, t, mask_id, generator):
    """(z, masked): each token of x (B, L) replaced by mask_id with probability t (B,)."""
    masked = torch.rand(x.shape, generator=generator) < t[:, None]
    return torch.where(masked, torch.full_like(x, mask_id), x), masked


def maskdiff_loss(model, x, mask_id, generator, weighted=True, t=None, eps=1e-3):
    """The negative bound on log p(x) in nats per token, estimated at one time per row: the
    cross-entropy summed over the masked positions, divided by t and by the length L, then
    averaged over rows. With weighted=False, the mean cross-entropy over masked positions
    (mask-predict's loss), which is not a bound. Draws t (uniform on [eps, 1], unless
    given), then the mask."""
    B, L = x.shape
    if t is None:
        t = eps + (1 - eps) * torch.rand(B, generator=generator)
    z, masked = mask_forward(x, t, mask_id, generator)
    ce = F.cross_entropy(_logits(model, z, mask_id).transpose(1, 2), x, reduction="none")
    ce = torch.where(masked, ce, torch.zeros_like(ce))
    if weighted:
        return (ce.sum(dim=1) / (t * L)).mean()
    return ce.sum() / masked.sum().clamp(min=1)


def maskdiff_sample(model, shape, mask_id, steps, generator):
    """Start fully masked at t = 1 and take `steps` equal steps to t = 0. From t to s, each
    masked token is revealed with probability (t - s) / t, drawn from the model's
    distribution at its position; the last step reveals all. Draws, per step, the tokens
    (one multinomial) and then which positions are revealed. Returns (B, L) long."""
    x = torch.full(shape, mask_id, dtype=torch.long)
    with torch.no_grad():
        for i in range(steps):
            t, s = 1 - i / steps, 1 - (i + 1) / steps
            probs = _logits(model, x, mask_id).softmax(dim=-1)
            draw = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1,
                                     generator=generator).view(shape)
            reveal = (x == mask_id) & (torch.rand(shape, generator=generator) < (t - s) / t)
            x = torch.where(reveal, draw, x)
    return x
