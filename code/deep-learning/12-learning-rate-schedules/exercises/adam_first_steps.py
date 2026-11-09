"""The 8-layer network of s08, no normalisation: the relative size of Adam's first updates, with and without warmup."""
import torch
from lab.images import load_fashion
from lab.nets import init_kaiming
from lab.schedules import warmup_cosine
from torch import nn
from torch.nn import functional as F

train_x, train_y, _, _ = load_fashion()
x, y = train_x[:10000].flatten(1), train_y[:10000]


def deep():
    layers, width = [], 784
    for _ in range(8):
        layers += [nn.Linear(width, 256), nn.ReLU()]
        width = 256
    return init_kaiming(nn.Sequential(*layers, nn.Linear(256, 10)))


for warmup in (0, 157):
    torch.manual_seed(0)
    model = deep()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    layer, rows = model[8], []
    for step, batch in enumerate(torch.randperm(10000).split(64)[:20]):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, 785, warmup, 0.01)
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        before = layer.weight.detach().clone()
        opt.step()
        if step in (0, 1, 2, 5, 10, 19):
            change = ((layer.weight - before).norm() / before.norm()).item()
            rows.append(f"{step}: {loss.item():.2f} / {change:.4f}")
    print(f"warmup {warmup:3d}  step: loss / relative change of layer 5's weights")
    print("   " + "   ".join(rows))
