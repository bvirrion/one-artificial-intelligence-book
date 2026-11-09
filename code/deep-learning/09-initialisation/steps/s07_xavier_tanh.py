import torch
from lab.images import load_fashion
from lab.nets import init_xavier, mlp
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:5000].flatten(1), train_y[:5000], test_x.flatten(1)


def build(start):
    model = mlp((784, *[128] * 20, 10), activation=nn.Tanh)
    if isinstance(start, float):
        for layer in model:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=start)
                nn.init.zeros_(layer.bias)
    elif start == "Xavier":
        init_xavier(model)
    else:
        init_xavier(model, gain=5 / 3)
    return model


def run(start, lr, seed):
    torch.manual_seed(seed)
    model = build(start)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(10):
        order = torch.randperm(5000)
        for i in range(0, 5000, 64):
            batch = order[i : i + 64]
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return (model(tx).argmax(1) == test_y).float().mean().item()


print("twenty tanh layers, 5000 images, 10 epochs: test accuracy, two seeds")
for start in (0.01, 1.0, "Xavier", "Xavier, gain 5/3"):
    for lr in (0.1, 0.03):
        print(f"{start!s:>17}  lr {lr:4}  {run(start, lr, 0):.3f}  {run(start, lr, 1):.3f}")
