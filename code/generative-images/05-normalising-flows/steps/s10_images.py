import math

import torch
from s09_dequant import LEVELS, bits_per_dim, digit_vectors
from torch import nn


class ConvCoupling(nn.Module):
    """Real NVP's checkerboard coupling: pixels of one colour scale and shift the others."""

    def __init__(self, parity, width=32, bound=2.0):
        super().__init__()
        r = torch.arange(8)
        self.register_buffer("mask", (((r[:, None] + r) % 2) == parity).float()[None, None])
        self.net = nn.Sequential(nn.Conv2d(1, width, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(width, 2, 3, padding=1))
        self.bound = bound

    def forward(self, x):
        log_scale, shift = self.net(x * self.mask).chunk(2, 1)
        log_scale = self.bound * torch.tanh(log_scale / self.bound) * (1 - self.mask)
        return x * log_scale.exp() + shift * (1 - self.mask), log_scale.flatten(1).sum(1)

    def inverse(self, y):
        log_scale, shift = self.net(y * self.mask).chunk(2, 1)
        log_scale = self.bound * torch.tanh(log_scale / self.bound) * (1 - self.mask)
        return (y - shift * (1 - self.mask)) * (-log_scale).exp()


class ImageFlow(nn.Module):
    def __init__(self, layers=8, width=32, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.ModuleList(ConvCoupling(i % 2, width) for i in range(layers))

    def log_prob(self, x):
        logdet = 0
        for layer in self.layers:
            x, ld = layer(x)
            logdet = logdet + ld
        return -0.5 * (x**2).flatten(1).sum(1) - 32 * math.log(2 * math.pi) + logdet

    def sample(self, n, generator):
        x = torch.randn(n, 1, 8, 8, generator=generator)
        for layer in reversed(self.layers):
            x = layer.inverse(x)
        return x


def train_image_flow(steps=2000, seed=0):
    x, _ = digit_vectors()
    x, flow = x.view(-1, 1, 8, 8), ImageFlow()
    g, opt = torch.Generator().manual_seed(seed), torch.optim.Adam(flow.parameters(), lr=1e-3)
    for _ in range(steps):
        xb = x[torch.randint(len(x), (64,), generator=g)]
        loss = -flow.log_prob((xb + torch.rand(xb.shape, generator=g)) / LEVELS).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return flow


if __name__ == "__main__":
    flow = train_image_flow()
    _, v = digit_vectors()
    u = torch.rand(v.shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ll = flow.log_prob(((v + u) / LEVELS).view(-1, 1, 8, 8)).mean()
    params = sum(p.numel() for p in flow.parameters())
    print(f"checkerboard flow, {params} parameters: {bits_per_dim(ll):.3f} bits per pixel"
          f" on test digits (chapter 2: gated PixelCNN 1.801, independent pixels 2.433)")
