"""Fine-tuning at batch size 2: let batch norm keep its statistics, or let them move?"""
import copy

import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)


def steps(model, size, count, frozen=False):
    opt = torch.optim.SGD(model.parameters(), lr=0.02)
    for _ in range(count):
        model.train()
        if frozen:
            for layer in model:
                if isinstance(layer, nn.BatchNorm1d):
                    layer.eval()
        batch = torch.randint(0, 10000, (size,))
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return (model(tx).argmax(1) == test_y).float().mean().item()


for seed in (0, 1):
    torch.manual_seed(seed)
    base = nn.Sequential(nn.Linear(784, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 10))
    start = steps(base, 128, 500)
    moving = steps(copy.deepcopy(base), 2, 1000)
    frozen = steps(copy.deepcopy(base), 2, 1000, frozen=True)
    print(f"seed {seed}: after 500 steps at 128 {start:.3f}; then 1000 steps at 2: statistics moving {moving:.3f}, "
          f"frozen {frozen:.3f}")
