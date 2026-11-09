import math

import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)
STEPS_PER_EPOCH = 157


def train(lr_at, epochs=10, seed=0):
    """SGD with momentum 0.9 on a 784-128-10 network; lr_at(step) sets the learning rate of every step."""
    torch.manual_seed(seed)
    model = mlp((784, 128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9)
    step, losses = 0, []
    for _ in range(epochs):
        total = 0.0
        for batch in torch.randperm(10000).split(64):
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step, total = step + 1, total + loss.item()
        losses.append(total / STEPS_PER_EPOCH)
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    return losses, accuracy


def show(name, losses, accuracy):
    print(f"{name:22s} loss at epochs 1 4 7 10: {' '.join(f'{v:.3f}' for v in losses[::3])}  test {accuracy:.3f}")


def range_test(low=1e-5, high=10.0):
    """One epoch, the learning rate multiplied by a constant factor at every step; the smoothed loss at each."""
    torch.manual_seed(0)
    model = mlp((784, 128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9)
    rows, smooth = [], None
    for step, batch in enumerate(torch.randperm(10000).split(64)):
        lr = low * (high / low) ** (step / (STEPS_PER_EPOCH - 1))
        for group in opt.param_groups:
            group["lr"] = lr
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        smooth = loss.item() if smooth is None else 0.8 * smooth + 0.2 * loss.item()
        rows.append((lr, smooth))
        if not math.isfinite(smooth) or smooth > 4 * min(s for _, s in rows):
            break
    return rows


rows = range_test()
bottom = min(range(len(rows)), key=lambda i: rows[i][1])
falls = [(rows[i + 5][1] - rows[i][1], rows[i + 2][0]) for i in range(bottom - 5)]
steepest, lowest = min(falls)[1], rows[bottom][0]
print(f"steepest fall near lr {steepest:.3f}; lowest smoothed loss at lr {lowest:.3f}")
for name, lr in (("steepest", steepest), ("lowest / 10", lowest / 10), ("lowest", lowest)):
    show(f"{name} {lr:.3f}", *train(lambda step, lr=lr: lr))
