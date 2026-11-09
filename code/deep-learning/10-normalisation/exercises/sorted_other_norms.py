"""One class per batch, under each normalisation: is it batch norm, or the batches?"""
import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)
NORMS = {"none": None, "batch": nn.BatchNorm1d, "layer": nn.LayerNorm}
order = torch.argsort(y, stable=True)
batches = [order[i : i + 64] for i in range(0, 10000, 64)]
for name, make in NORMS.items():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 128), *([make(128)] if make else []), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(3):
        for k in torch.randperm(len(batches)).tolist():
            loss = F.cross_entropy(model(x[batches[k]]), y[batches[k]])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
        print(f"{name:6s} one class per batch: test accuracy {accuracy:.3f}")
