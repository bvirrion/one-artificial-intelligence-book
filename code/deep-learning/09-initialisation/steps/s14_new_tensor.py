import torch
from lab.images import load_digits
from lab.nets import mlp
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)


def run(name, restart):
    torch.manual_seed(0)
    model = mlp((64, 64, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    restart(model)
    before = model[0].weight.detach().clone()
    for _ in range(500):
        loss = F.cross_entropy(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    moved = (model[0].weight - before).abs().max().item()
    accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    print(f"{name:12s} loss {loss.item():.3f}  test accuracy {accuracy:.3f}  first layer moved by {moved:.3f}")


def in_place(model):
    for layer in (model[0], model[2]):
        nn.init.kaiming_normal_(layer.weight)


def new_tensors(model):
    for layer in (model[0], model[2]):
        layer.weight = nn.Parameter(nn.init.kaiming_normal_(torch.empty_like(layer.weight)))


run("in place", in_place)
run("new tensors", new_tensors)
