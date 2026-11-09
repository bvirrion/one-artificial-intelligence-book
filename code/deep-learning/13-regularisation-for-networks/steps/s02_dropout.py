import torch
from torch import nn


class Dropout(nn.Module):
    """Zero each value with probability p in training, and scale the survivors by 1/(1-p)."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, h):
        if not self.training or self.p == 0:
            return h
        keep = torch.empty_like(h).bernoulli_(1 - self.p)
        return h * keep / (1 - self.p)


h = torch.ones(4, 100_000)
ours, theirs = Dropout(0.5), nn.Dropout(0.5)
torch.manual_seed(0)
a = ours(h)
torch.manual_seed(0)
b = theirs(h)
print(f"kept fraction {(a != 0).float().mean().item():.4f}   values kept {a.unique().tolist()}")
print(f"mean in training {a.mean().item():.4f}   largest difference from nn.Dropout {(a - b).abs().max().item()}")
ours.eval()
print(f"in evaluation the layer returns its input: {torch.equal(ours(h), h)}")
