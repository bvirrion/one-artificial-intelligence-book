import torch
from lab.toy2d import sample
from s01_quantise import quantise
from torch import nn


class TinyVQ(nn.Module):
    """A 2D autoencoder with eight codes between its encoder and its decoder."""

    def __init__(self, codes=8, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.enc = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2))
        self.dec = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2))
        self.codebook = nn.Parameter(torch.randn(codes, 2))

    def forward(self, x):
        q, _ = quantise(self.enc(x), self.codebook)
        return self.dec(q)


def grad_norm(part):
    """The norm of the gradient that reached a module or a parameter, or "none"."""
    params = part.parameters() if isinstance(part, nn.Module) else [part]
    grads = [p.grad.flatten() for p in params if p.grad is not None]
    return f"{torch.cat(grads).norm():.4f}" if grads else "none"


def train(model, x, steps=500, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps + 1):
        loss = ((model(x) - x) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        if step % 100 == 0:
            print(f"step {step:3d}  loss {loss.item():.3f}  gradient norms: encoder"
                  f" {grad_norm(model.enc)}, codebook {grad_norm(model.codebook)},"
                  f" decoder {grad_norm(model.dec)}")
        opt.step()
    return model


if __name__ == "__main__":
    x = sample("ring8", 2000, torch.Generator().manual_seed(0)).float()
    train(TinyVQ(), x)
