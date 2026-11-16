import torch
from torch import nn


class AffineCoupling(nn.Module):
    """Keep the coordinates where mask = 1; scale, shift the rest as functions of them."""

    def __init__(self, mask, hidden=64, bound=None):
        super().__init__()
        d = len(mask)
        self.register_buffer("mask", mask.float())
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                 nn.ReLU(), nn.Linear(hidden, 2 * d))
        self.bound = bound  # None: the log-scale is unbounded

    def scale_shift(self, kept):
        log_scale, shift = self.net(kept).chunk(2, -1)
        if self.bound is not None:
            log_scale = self.bound * torch.tanh(log_scale / self.bound)
        free = 1 - self.mask
        return log_scale * free, shift * free

    def forward(self, x):
        """x -> y, and log |det dy/dx| per row: the sum of the log-scales."""
        log_scale, shift = self.scale_shift(x * self.mask)
        return x * log_scale.exp() + shift, log_scale.sum(-1)

    def inverse(self, y):
        log_scale, shift = self.scale_shift(y * self.mask)  # the kept half is unchanged
        return (y - shift) * (-log_scale).exp()


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = AffineCoupling(torch.tensor([1, 0, 1, 0]))
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(0))
    y, logdet = layer(x)
    print("kept coordinates unchanged:", torch.equal(y[:, [0, 2]], x[:, [0, 2]]))
    jac = torch.autograd.functional.jacobian(lambda v: layer(v[None])[0][0], x[0])
    print("Jacobian of the first point (rows: outputs):")
    for row in jac:
        print("  " + " ".join(f"{v:7.3f}" for v in row.tolist()))
