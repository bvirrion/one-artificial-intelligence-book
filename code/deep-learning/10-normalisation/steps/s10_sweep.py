import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)
NORMS = {"batch": nn.BatchNorm1d, "layer": nn.LayerNorm, "group": lambda c: nn.GroupNorm(8, c)}


def run(norm, batch_size, seed, steps=1000):
    torch.manual_seed(seed)
    make = NORMS[norm]
    model = nn.Sequential(nn.Linear(784, 128), make(128), nn.ReLU(), nn.Linear(128, 128), make(128), nn.ReLU(),
                          nn.Linear(128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(steps):
        batch = torch.randint(0, 10000, (batch_size,))
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return (model(tx).argmax(1) == test_y).float().mean().item()


print("1000 steps at each batch size, lr 0.05: test accuracy, two seeds")
for batch_size in (2, 4, 16, 128):
    row = "  ".join(f"{norm} {run(norm, batch_size, 0):.3f} {run(norm, batch_size, 1):.3f}" for norm in NORMS)
    print(f"batch {batch_size:3d}  {row}")
