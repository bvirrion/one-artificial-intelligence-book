import torch
from lab.denoisers import time_embedding
from torch import nn


class Denoiser(nn.Module):
    """An MLP from (x_k, embedding of t = k / T) to a guess of the noise in x_k."""

    def __init__(self, dim=2, width=128, emb=32, use_t=True, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb, self.use_t = emb, use_t
        self.net = nn.Sequential(nn.Linear(dim + emb, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dim))

    def forward(self, x, t, cond=None):
        e = time_embedding(t if self.use_t else torch.zeros_like(t), self.emb)
        return self.net(torch.cat([x.float(), e], dim=1))


if __name__ == "__main__":
    model = Denoiser()
    t = torch.tensor([0.001, 0.25, 1.0])
    e = time_embedding(t, 32)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    print("embedding of t = 0.001, 0.25, 1:", tuple(e.shape), "first four of each:")
    for row in e:
        print("  ", " ".join(f"{v:+.3f}" for v in row[:4]))
    print("output shape:", tuple(model(torch.zeros(3, 2), t).shape))
