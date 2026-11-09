import torch
from lab.images import load_digits
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)


def run(start, lr=0.1):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 8), nn.Tanh(), nn.Linear(8, 10))
    if start is not None:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(start)
    before = model[0].weight.detach().clone()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(500):
        loss = F.cross_entropy(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    w = model[0].weight
    gap, moved = (w - w[0]).abs().max().item(), (w - before).abs().max().item()
    accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    print(f"start {start!s:>5} lr {lr}  moved {moved:.3f}  gap between the 8 units {gap:.2e}  accuracy {accuracy:.3f}")


run(0.0)
run(0.01)
run(None)
run(0.01, lr=0.5)
