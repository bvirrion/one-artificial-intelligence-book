"""Train with s05's dropout without the rescale, then evaluate as Srivastava et al. do: hidden outputs times 1 - p."""
import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:1000], train_y[:1000]


class Dropout(nn.Module):
    """Keep each value with probability 1 - p in training, with no rescale; at test, multiply by `test_scale`."""

    def __init__(self, p, test_scale):
        super().__init__()
        self.p, self.test_scale = p, test_scale

    def forward(self, h):
        if not self.training:
            return h * self.test_scale
        return h * torch.empty_like(h).bernoulli_(1 - self.p)


for name, test_scale in (("no scaling at test", 1.0), ("times 1 - p at test", 0.5)):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), Dropout(0.5, test_scale),
                          nn.Linear(256, 256), nn.ReLU(), Dropout(0.5, test_scale), nn.Linear(256, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(50):
        for batch in torch.randperm(1000).split(64):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        out = model(test_x)
    acc, loss = (out.argmax(1) == test_y).float().mean().item(), F.cross_entropy(out, test_y).item()
    print(f"{name:20s} test acc {acc:.3f}  test loss {loss:.3f}")
