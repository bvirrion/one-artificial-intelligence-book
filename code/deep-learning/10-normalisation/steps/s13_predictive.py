import torch
from lab.images import load_fashion
from lab.nets import init_kaiming
from torch import nn
from torch.nn import functional as F

train_x, train_y, _, _ = load_fashion()
x, y = train_x[:10000].flatten(1), train_y[:10000]


def deep(norm, depth=10, width=64):
    layers, size = [], 784
    for _ in range(depth):
        layers += [nn.Linear(size, width), *([nn.BatchNorm1d(width)] if norm else []), nn.ReLU()]
        size = width
    return init_kaiming(nn.Sequential(*layers, nn.Linear(width, 10)))


def gradient(model, xb, yb):
    model.zero_grad()
    loss = F.cross_entropy(model(xb), yb)
    loss.backward()
    return loss.item(), torch.cat([p.grad.flatten() for p in model.parameters()])


def probe(model, xb, yb, lr):
    """How much the loss and the gradient change along the gradient, for steps up to 4 times the learning rate."""
    loss, g = gradient(model, xb, yb)
    start = [p.detach().clone() for p in model.parameters()]
    losses, changes = [], []
    for factor in (0.5, 1.0, 2.0, 4.0):
        offset = 0
        with torch.no_grad():
            for p, p0 in zip(model.parameters(), start, strict=True):
                p.copy_(p0 - factor * lr * g[offset : offset + p.numel()].view_as(p))
                offset += p.numel()
        new_loss, new_g = gradient(model, xb, yb)
        losses.append(new_loss)
        changes.append((new_g - g).norm().item() / g.norm().item())
    with torch.no_grad():
        for p, p0 in zip(model.parameters(), start, strict=True):
            p.copy_(p0)
    return max(losses) - min(losses), max(changes)


for norm in (False, True):
    torch.manual_seed(0)
    model, lr = deep(norm), 0.05
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    spreads, changes = [], []
    for step, batch in enumerate(torch.randperm(10000).split(64)):
        if step % 15 == 0:
            spread, change = probe(model, x[batch], y[batch], lr)
            spreads.append(spread)
            changes.append(change)
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    spreads, changes = torch.tensor(spreads), torch.tensor(changes)
    name = "with" if norm else "without"
    print(f"{name} batch norm: over {len(spreads)} points of one epoch, median range of the loss "
          f"{spreads.median().item():.3f}, median relative change of the gradient {changes.median().item():.3f}")
