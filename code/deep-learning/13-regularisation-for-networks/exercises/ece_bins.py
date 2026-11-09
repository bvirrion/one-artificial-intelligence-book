"""The expected calibration error of one model, measured with 5, 10, 20 and 50 bins and with equal-count bins."""
import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:1000], train_y[:1000]


def ece(confidence, right, edges):
    """Sum over bins of (share of images) * |accuracy - mean confidence|; bin b is (edges[b], edges[b+1]]."""
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.any():
            total += inside.float().mean().item() * abs(right[inside].mean().item() - confidence[inside].mean().item())
    return total


for smoothing in (0.0, 0.1):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                          nn.Linear(256, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(50):
        for batch in torch.randperm(1000).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch], label_smoothing=smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        confidence, guess = model(test_x).softmax(1).max(1)
    right = (guess == test_y).float()
    widths = [ece(confidence, right, torch.linspace(0, 1, bins + 1)) for bins in (5, 10, 20, 50)]
    quantiles = torch.quantile(confidence, torch.linspace(0, 1, 11))
    quantiles[0] = 0.0
    counts = ece(confidence, right, quantiles)
    print(f"smoothing {smoothing}: equal-width 5/10/20/50 bins " + " ".join(f"{v:.3f}" for v in widths)
          + f"   10 equal-count bins {counts:.3f}   accuracy {right.mean():.3f} confidence {confidence.mean():.3f}")
