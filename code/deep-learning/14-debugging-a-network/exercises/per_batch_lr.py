"""The rate a cosine schedule of T_max = 10 gives when stepped per batch, and the run sized in batches instead."""
import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

opt = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
rates = []
for _ in range(41):
    rates.append(opt.param_groups[0]["lr"])
    opt.step()
    scheduler.step()
print("rate at batches 0, 5, ..., 40: " + " ".join(f"{r:.5f}" for r in rates[::5]))

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:2000], train_y[:2000]
for name, t_max, per_batch in (("per epoch, T_max 10", 10, False), ("per batch, T_max 10", 10, True),
                               ("per batch, T_max 320", 320, True)):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                          nn.Dropout(0.2), nn.Linear(256, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max)
    for _ in range(10):
        for batch in torch.randperm(2000).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if per_batch:
                scheduler.step()
        if not per_batch:
            scheduler.step()
    model.eval()
    with torch.no_grad():
        accuracy = (model(test_x).argmax(1) == test_y).float().mean().item()
    print(f"{name:22s} last rate {opt.param_groups[0]['lr']:.6f}   test {accuracy:.3f}")
