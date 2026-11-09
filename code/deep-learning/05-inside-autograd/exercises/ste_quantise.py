"""Train weights through a rounding, with the true gradient and with the straight-through one."""
import torch
from torch.autograd import Function


class StraightThrough(Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, g):
        return g


def fit(quantise, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(256, 4)
    y = x @ torch.tensor([3.0, -2.0, 1.0, 0.0])
    w = torch.zeros(4, requires_grad=True)
    w.data += 0.2 * torch.randn(4)
    for _ in range(300):
        loss = ((x @ quantise(w) - y) ** 2).mean()
        if not loss.requires_grad:
            return loss.item(), w.detach().round().tolist()
        loss.backward()
        with torch.no_grad():
            w -= 0.02 * w.grad
            w.grad.zero_()
    return loss.item(), w.detach().round().tolist()


a, b = fit(lambda w: w.round())
print(f"plain round: loss {a:.3f}, weights {b}")
a, b = fit(StraightThrough.apply)
print(f"straight-through: loss {a:.3f}, weights {b}")
