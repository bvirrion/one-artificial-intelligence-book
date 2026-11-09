"""Three runs of the chapter's network with SGD (momentum 0.9) in place of Adam: healthy, no zero_grad, raw pixels."""
import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()


def run(lr, zero_grad=True, scale=1.0, seed=0):
    torch.manual_seed(seed)
    x, y, tx = train_x[:2000] * scale, train_y[:2000], test_x * scale
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                          nn.Dropout(0.2), nn.Linear(256, 10))
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    losses = []
    for _ in range(10):
        total = 0.0
        for batch in torch.randperm(2000).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            if zero_grad:
                opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        losses.append(total / 32)
    model.eval()
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    return losses, accuracy


for name, options in (("healthy", {}), ("no zero_grad", {"zero_grad": False}), ("raw pixels", {"scale": 255.0})):
    for lr in (0.01, 0.001):
        losses, accuracy = run(lr, **options)
        print(f"{name:13s} lr {lr:<6} loss at epochs 1 5 10: {losses[0]:9.3f} {losses[4]:9.3f} {losses[9]:9.3f}"
              f"   test {accuracy:.3f}")
