import torch
from lab.images import load_fashion
from lab.nets import init_kaiming
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)


class Shake(nn.Module):
    """Santurkar et al.'s noise after batch norm: a new scale and shift per unit at each step, jittered per example."""

    def forward(self, h):
        if not self.training:
            return h
        mu = torch.empty(h.shape[1]).uniform_(-0.5, 0.5)
        sigma = torch.empty(h.shape[1]).uniform_(1.0, 1.25)
        shift = mu + torch.empty_like(h).uniform_(-0.1, 0.1)
        scale = sigma + 0.1 * torch.randn_like(h)
        return scale * h + shift


def deep(kind, depth=30, width=64):
    layers, size = [], 784
    for _ in range(depth):
        norm = {"none": [], "batch norm": [nn.BatchNorm1d(width)],
                "batch norm, noisy": [nn.BatchNorm1d(width), Shake()]}
        layers += [nn.Linear(size, width), *norm[kind], nn.ReLU()]
        size = width
    return init_kaiming(nn.Sequential(*layers, nn.Linear(width, 10)))


print("30 layers, lr 0.1, 3 epochs, two seeds: mean training loss over the last epoch, in training mode; test accuracy")
for kind in ("none", "batch norm", "batch norm, noisy"):
    results = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        model = deep(kind)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(3):
            total = 0.0
            for batch in torch.randperm(10000).split(64):
                loss = F.cross_entropy(model(x[batch]), y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
        model.eval()
        with torch.no_grad():
            accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
        results.append(f"{total / 157:.3f} {accuracy:.3f}")
    print(f"{kind:17s}  seed 0: {results[0]}   seed 1: {results[1]}")
