import torch
import torch.nn.functional as F


def neg_elbo(encode, decode, x, generator):
    """Batch mean of -log p(x | z) + KL(q(z | x) || N(0, I)), in nats per example,
    for a Bernoulli decoder that returns logits. One z per example."""
    mean, logvar = encode(x)
    eps = torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
    z = mean + torch.exp(0.5 * logvar) * eps  # gradients reach mean and logvar
    logits = decode(z).reshape(x.shape)
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
    rec = rec.reshape(len(x), -1).sum(1)  # a sum over pixels: a log-likelihood
    kl = 0.5 * (mean ** 2 + logvar.exp() - 1 - logvar).sum(1)
    return (rec + kl).mean()
