import math

import torch
from s01_sequence import digits
from s02_count import bits_per_dim, fit_independent
from s04_network import PixelCNN
from torch.nn import functional as F


def nll_bits(model, x):
    """Bits per pixel of x under the model: cross-entropy in nats, divided by log 2."""
    return F.cross_entropy(model(x), x[:, 0]).item() / math.log(2)


def train(model, data, steps=1000, batch=64, lr=2e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        x = data[torch.randint(len(data), (batch,), generator=g)]
        loss = F.cross_entropy(model(x), x[:, 0])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


if __name__ == "__main__":
    tr, _, te, _ = digits()
    model = train(PixelCNN(), tr)
    with torch.no_grad():
        print(f"PixelCNN: train {nll_bits(model, tr):.3f}, test {nll_bits(model, te):.3f}"
              " bits per pixel")
    print(f"independent pixels: test {bits_per_dim(fit_independent(tr), te):.3f}")
