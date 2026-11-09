import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)
PLACES = {
    "linear, norm, relu": lambda a, b: [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()],
    "linear, relu, norm": lambda a, b: [nn.Linear(a, b), nn.ReLU(), nn.BatchNorm1d(b)],
    "linear without bias, norm, relu": lambda a, b: [nn.Linear(a, b, bias=False), nn.BatchNorm1d(b), nn.ReLU()],
}
for name, block in PLACES.items():
    scores = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        model = nn.Sequential(*block(784, 128), *block(128, 128), nn.Linear(128, 10))
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        for _ in range(3):
            for batch in torch.randperm(10000).split(64):
                loss = F.cross_entropy(model(x[batch]), y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            scores.append((model(tx).argmax(1) == test_y).float().mean().item())
    count = sum(p.numel() for p in model.parameters())
    print(f"{name:31s}  {count} parameters  test accuracy, two seeds: {scores[0]:.3f} {scores[1]:.3f}")
