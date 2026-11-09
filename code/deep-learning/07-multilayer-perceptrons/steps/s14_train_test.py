import torch
from lab.images import make_spirals
from lab.nets import mlp
from torch import nn

test_x, test_y = make_spirals(2000, seed=1)
print(" points  train accuracy  test accuracy")
for n in (20, 60, 200, 600):
    x, y = make_spirals(n, seed=0, noise=0.08)
    torch.manual_seed(0)
    model = mlp((2, 256, 256, 2))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(4000):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        train = (model(x).argmax(1) == y).float().mean().item()
        test = (model(test_x).argmax(1) == test_y).float().mean().item()
    print(f"{n:7d}  {train:14.3f}  {test:13.3f}")
