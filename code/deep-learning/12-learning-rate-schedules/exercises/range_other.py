"""The range test and the 'lowest / 10' reading on two other set-ups, each checked by a 5-epoch run at the reading."""
import math

import torch
from lab.images import load_fashion
from lab.nets import init_kaiming, mlp
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)


def deep_bn():
    layers, width = [], 784
    for _ in range(4):
        layers += [nn.Linear(width, 256), nn.BatchNorm1d(256), nn.ReLU()]
        width = 256
    return init_kaiming(nn.Sequential(*layers, nn.Linear(256, 10)))


SETUPS = {
    "784-128-10, Adam": (lambda: mlp((784, 128, 10)), lambda p: torch.optim.Adam(p, lr=0.0)),
    "4 layers + batch norm, SGD 0.9": (deep_bn, lambda p: torch.optim.SGD(p, lr=0.0, momentum=0.9)),
}


def run(make_model, make_opt, lr_at, epochs, stop=False):
    torch.manual_seed(0)
    model, rows, smooth = make_model(), [], None
    opt = make_opt(model.parameters())
    step = 0
    for _ in range(epochs):
        for batch in torch.randperm(10000).split(64):
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            smooth = loss.item() if smooth is None else 0.8 * smooth + 0.2 * loss.item()
            rows.append((lr_at(step), smooth))
            step += 1
            if stop and (not math.isfinite(smooth) or smooth > 4 * min(s for _, s in rows)):
                return rows, None
    model.eval()
    with torch.no_grad():
        return rows, (model(tx).argmax(1) == test_y).float().mean().item()


for name, (make_model, make_opt) in SETUPS.items():
    rows, _ = run(make_model, make_opt, lambda step: 1e-5 * 1e6 ** (step / 156), epochs=1, stop=True)
    lowest = min(rows, key=lambda row: row[1])[0]
    scores = [run(make_model, make_opt, lambda step, lr=lr: lr, epochs=5)[1] for lr in (lowest / 10, lowest)]
    print(f"{name:32s} lowest loss at lr {lowest:.4f}; test at lowest / 10: {scores[0]:.3f},"
          f" at lowest: {scores[1]:.3f}")
