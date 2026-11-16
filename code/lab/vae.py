"""Variational autoencoders: an MLP one for vectors and a convolutional one for latent
diffusion (Book 12, ch. 3, 6 and 19).

A model has encode(x) -> (mean, logvar) of the Gaussian q(z | x), decode(z) -> the decoder's
output (logits for "bernoulli", the mean for "gaussian"), nll(x, out) -> -log p(x | z) per
example in nats, and mean(out) -> the expected x. Every random draw comes from the generator
passed in, and building a model leaves the global random state alone.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from lab.denoisers import _seeded

LOG_2PI = math.log(2 * math.pi)


def reparameterise(mean, logvar, generator):
    """z = mean + exp(logvar / 2) * eps, eps ~ N(0, I) from generator."""
    eps = torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
    return mean + (0.5 * logvar).exp() * eps


def gaussian_kl(mean, logvar):
    """KL(N(mean, exp(logvar)) || N(0, 1)) for each latent number, same shape as mean."""
    return 0.5 * (mean ** 2 + logvar.exp() - 1.0 - logvar)


class _Likelihood(nn.Module):
    """The decoder's likelihood: Bernoulli on logits, or Gaussian with one learned variance."""

    def _init_likelihood(self, likelihood):
        if likelihood not in ("bernoulli", "gaussian"):
            raise ValueError("likelihood must be 'bernoulli' or 'gaussian'")
        self.likelihood = likelihood
        if likelihood == "gaussian":
            self.obs_logvar = nn.Parameter(torch.zeros(()))

    def nll(self, x, out):
        B = len(x)
        out = out.reshape(x.shape)
        if self.likelihood == "bernoulli":
            per = F.binary_cross_entropy_with_logits(out, x, reduction="none")
        else:
            per = 0.5 * (LOG_2PI + self.obs_logvar + (x - out) ** 2 / self.obs_logvar.exp())
        return per.reshape(B, -1).sum(dim=1)

    def mean(self, out):
        return torch.sigmoid(out) if self.likelihood == "bernoulli" else out

    def forward(self, x, generator):
        """(decoder output, mean, logvar, z) for one sampled z per example."""
        mean, logvar = self.encode(x)
        z = reparameterise(mean, logvar, generator)
        return self.decode(z), mean, logvar, z

    def reconstruct(self, x):
        """The expected x decoded from the posterior mean: no randomness."""
        return self.mean(self.decode(self.encode(x)[0]))

    def generate(self, n, generator, size=None):
        """n samples of the expected x for z ~ N(0, I)."""
        z = torch.randn((n,) + self.latent_shape(size), generator=generator)
        return self.mean(self.decode(z))


class MLPVAE(_Likelihood):
    """x (B, *shape) with dim = prod(shape) numbers -> a latent vector (B, latent).

    decode returns (B, *shape) when shape is given, else (B, dim).
    """

    def __init__(self, dim, latent, width=256, depth=2, likelihood="bernoulli", shape=None,
                 seed=0):
        super().__init__()
        self.dim, self.latent = dim, latent
        self.shape = tuple(shape) if shape is not None else None
        self._init_likelihood(likelihood)

        def mlp(i, o):
            layers, d = [], i
            for _ in range(depth):
                layers += [nn.Linear(d, width), nn.SiLU()]
                d = width
            return nn.Sequential(*layers, nn.Linear(d, o))

        def build():
            self.encoder = mlp(dim, 2 * latent)
            self.decoder = mlp(latent, dim)
        _seeded(seed, build)

    def latent_shape(self, size=None):
        return (self.latent,)

    def encode(self, x):
        mean, logvar = self.encoder(x.reshape(len(x), self.dim)).chunk(2, dim=1)
        return mean, logvar

    def decode(self, z):
        out = self.decoder(z)
        return out.reshape((len(z),) + self.shape) if self.shape is not None else out


class ConvVAE(_Likelihood):
    """Images (B, C, H, W) -> latents (B, latent_channels, H / 2^halvings, W / 2^halvings).

    The encoder halves the size with strided convolutions; the decoder doubles it back with a
    nearest-neighbour upsample and a convolution, which avoids the checkerboard artefacts of
    transposed convolutions.
    """

    def __init__(self, in_channels=1, latent_channels=4, width=32, halvings=2,
                 likelihood="gaussian", seed=0):
        super().__init__()
        self.in_channels, self.latent_channels, self.halvings = in_channels, latent_channels, \
            halvings
        self._init_likelihood(likelihood)

        def build():
            enc, c = [nn.Conv2d(in_channels, width, 3, padding=1), nn.SiLU()], width
            for _ in range(halvings):
                enc += [nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.SiLU()]
                c *= 2
            enc += [nn.Conv2d(c, c, 3, padding=1), nn.SiLU(), nn.Conv2d(c, 2 * latent_channels, 1)]
            self.encoder = nn.Sequential(*enc)
            dec = [nn.Conv2d(latent_channels, c, 3, padding=1), nn.SiLU()]
            for _ in range(halvings):
                dec += [nn.Upsample(scale_factor=2, mode="nearest"),
                        nn.Conv2d(c, c // 2, 3, padding=1), nn.SiLU()]
                c //= 2
            dec += [nn.Conv2d(c, in_channels, 3, padding=1)]
            self.decoder = nn.Sequential(*dec)
        _seeded(seed, build)

    def latent_shape(self, size):
        H, W = (size, size) if isinstance(size, int) else size
        m = 2 ** self.halvings
        if H % m or W % m:
            raise ValueError(f"image size {(H, W)} is not a multiple of {m}")
        return (self.latent_channels, H // m, W // m)

    def encode(self, x):
        self.latent_shape(tuple(x.shape[2:]))
        mean, logvar = self.encoder(x).chunk(2, dim=1)
        return mean, logvar

    def decode(self, z):
        return self.decoder(z)


def elbo_terms(model, x, generator, beta=1.0, free_bits=0.0):
    """{"rec", "kl", "loss", "elbo"}: the batch means of -log p(x | z) and of the KL (nats per
    example), the loss rec + beta * KL, and the ELBO -(rec + kl). With free_bits, each latent
    number's batch-mean KL counts at least free_bits nats in the loss (Kingma et al. 2016)."""
    out, mean, logvar, _ = model(x, generator)
    rec = model.nll(x, out)
    kl_each = gaussian_kl(mean, logvar).reshape(len(x), -1)
    kl = kl_each.sum(dim=1)
    kl_loss = kl_each.mean(dim=0).clamp(min=free_bits).sum() if free_bits > 0 else kl.mean()
    return {"rec": rec.mean(), "kl": kl.mean(), "loss": rec.mean() + beta * kl_loss,
            "elbo": -(rec + kl).mean()}


def train_vae(model, data, steps, batch=128, lr=1e-3, seed=0, beta=1.0, free_bits=0.0,
              beta_warmup=0, log=None, log_every=100):
    """Adam on elbo_terms; beta rises linearly from 0 over beta_warmup steps (KL annealing).
    data: a tensor of examples. Returns {"rec": [...], "kl": [...]} per step."""
    generator = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"rec": [], "kl": []}
    model.train()
    for step in range(1, steps + 1):
        x = data[torch.randint(0, len(data), (batch,), generator=generator)]
        b = beta * min(1.0, step / beta_warmup) if beta_warmup else beta
        terms = elbo_terms(model, x, generator, b, free_bits)
        opt.zero_grad(set_to_none=True)
        terms["loss"].backward()
        opt.step()
        hist["rec"].append(float(terms["rec"]))
        hist["kl"].append(float(terms["kl"]))
        if log is not None and (step % log_every == 0 or step == steps):
            log(step, hist["rec"][-1], hist["kl"][-1])
    model.eval()
    return hist


def latent_scale(model, x):
    """1 / std of the posterior means over x: the factor that gives latents unit variance
    before a diffusion model is trained on them (Rombach et al. 2022)."""
    with torch.no_grad():
        return float(1.0 / model.encode(x)[0].std())


def iw_log_likelihood(model, x, generator, k=64):
    """The importance-weighted estimate of log p(x) per example (B,), from k draws of q(z | x)
    (Burda, Grosse and Salakhutdinov 2016). k = 1 is the ELBO; it tightens as k grows."""
    with torch.no_grad():
        mean, logvar = model.encode(x)
        logs = []
        for _ in range(k):
            z = reparameterise(mean, logvar, generator)
            log_pz = -0.5 * (LOG_2PI + z ** 2)
            log_qz = -0.5 * (LOG_2PI + logvar + (z - mean) ** 2 / logvar.exp())
            log_w = -model.nll(x, model.decode(z)) + \
                (log_pz - log_qz).reshape(len(x), -1).sum(dim=1)
            logs.append(log_w)
        return torch.logsumexp(torch.stack(logs), dim=0) - math.log(k)
