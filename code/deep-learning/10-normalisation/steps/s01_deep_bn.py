import torch
from lab.images import load_fashion
from lab.nets import init_kaiming
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)


def deep(norm, depth=30, width=64):
    layers, size = [], 784
    for _ in range(depth):
        layers += [nn.Linear(size, width), *([nn.BatchNorm1d(width)] if norm else []), nn.ReLU()]
        size = width
    return init_kaiming(nn.Sequential(*layers, nn.Linear(width, 10)))


for lr, norm in ((0.1, False), (0.1, True), (0.02, False), (0.02, True)):
    torch.manual_seed(0)
    model = deep(norm)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    print(f"lr {lr}, {'with batch norm' if norm else 'without'}")
    for epoch in range(1, 6):
        model.train()
        for batch in torch.randperm(10000).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
        print(f"  epoch {epoch}  last batch loss {loss.item():.3f}  test accuracy {accuracy:.3f}")
