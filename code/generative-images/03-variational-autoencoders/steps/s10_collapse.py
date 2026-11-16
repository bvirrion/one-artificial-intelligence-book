import math

import torch
from lab.images import load_digits
from lab.vae import gaussian_kl
from torch import nn
from torch.nn import functional as F


class MaskedConv2d(nn.Conv2d):
    """Chapter 2's masked convolution: mask A hides the centre, mask B keeps it."""

    def __init__(self, cin, cout, k, mask_type):
        super().__init__(cin, cout, k, padding=k // 2)
        mask = torch.ones(k, k)
        mask[k // 2, k // 2 + (mask_type == "B"):] = 0
        mask[k // 2 + 1:] = 0
        self.register_buffer("mask", mask)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, padding=self.padding)


class DigitVAE(nn.Module):
    """8x8 digits in 17 levels; the decoder is per-pixel (factorised) or a PixelCNN head."""

    def __init__(self, latent=8, width=32, head="factorised", seed=0):
        torch.manual_seed(seed)
        super().__init__()
        self.head, self.width = head, width
        self.enc = nn.Sequential(nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, 2 * latent))
        out = 64 * 17 if head == "factorised" else width  # one bias per channel
        self.dec = nn.Sequential(nn.Linear(latent, 256), nn.SiLU(), nn.Linear(256, out))
        if head == "pixelcnn":
            self.first = MaskedConv2d(1, width, 3, "A")
            self.body = nn.ModuleList(MaskedConv2d(width, width, 3, "B") for _ in range(5))
            self.out = MaskedConv2d(width, 17, 1, "B")

    def logits(self, x, z):
        if self.head == "factorised":
            return self.dec(z).view(-1, 17, 1, 8, 8)[:, :, 0]
        h = self.first(x.float() / 16) + self.dec(z)[:, :, None, None]
        for conv in self.body:
            h = h + conv(torch.relu(h))
        return self.out(torch.relu(h))

    def terms(self, x, generator):
        """(reconstruction nats, KL nats per unit (latent,)) averaged over the batch."""
        mean, logvar = self.enc(x.flatten(1).float() / 16).chunk(2, 1)
        z = mean + (0.5 * logvar).exp() * torch.randn(mean.shape, generator=generator)
        rec = F.cross_entropy(self.logits(x, z), x[:, 0], reduction="sum") / len(x)
        return rec, gaussian_kl(mean, logvar).mean(0)


def train(model, x, steps=1500, free_bits=0.0, warmup=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for step in range(1, steps + 1):
        rec, kl = model.terms(x[torch.randint(len(x), (64,), generator=g)], g)
        beta = min(1.0, step / warmup) if warmup else 1.0
        loss = rec + beta * kl.clamp(min=free_bits).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def digits():
    tx, ty, vx, vy = load_digits()
    return (tx * 16).round().long(), ty, (vx * 16).round().long(), vy


def report(name, model, x):
    """Test bits per pixel of the bound, the KL, and the active units of the code."""
    with torch.no_grad():
        rec, kl = model.terms(x, torch.Generator().manual_seed(0))
        bpd = (rec + kl.sum()).item() / (64 * math.log(2))
        mean = model.enc(x.flatten(1).float() / 16).chunk(2, 1)[0]
    active = int((mean.var(0) > 0.01).sum())
    print(f"{name:18s} bound {bpd:.3f} bits/pixel, KL {kl.sum():5.2f} nats, active {active}")


if __name__ == "__main__":
    tx, _, vx, _ = digits()
    for head in ("factorised", "pixelcnn"):
        report(f"{head} decoder", train(DigitVAE(head=head), tx), vx)
