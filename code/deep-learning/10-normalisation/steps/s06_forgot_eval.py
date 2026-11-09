import copy

import torch
from lab.images import load_digits
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(),
                      nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(300):
    batch = torch.randint(0, len(x), (32,))
    loss = F.cross_entropy(model(x[batch]), train_y[batch])
    opt.zero_grad()
    loss.backward()
    opt.step()


def accuracy(trained, mode, size, order):
    net = copy.deepcopy(trained).train(mode == "train")
    correct = 0
    with torch.no_grad():
        for i in range(0, len(order), size):
            idx = order[i : i + size]
            correct += (net(tx[idx]).argmax(1) == test_y[idx]).sum().item()
    return correct / len(order)


shuffled, by_class = torch.randperm(len(tx)), torch.argsort(test_y, stable=True)
for mode in ("train", "eval"):
    for size, order, name in ((397, shuffled, "shuffled"), (16, shuffled, "shuffled"), (16, by_class, "by class")):
        score = accuracy(model, mode, size, order)
        print(f"{mode:5s} mode  batches of {size:3d}, {name:8s}  test accuracy {score:.3f}")
