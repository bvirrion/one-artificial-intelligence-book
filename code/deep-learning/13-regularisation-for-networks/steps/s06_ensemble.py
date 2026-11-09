import statistics

import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F


class Dropout(nn.Module):
    """Zero each value with probability p in training, and scale the survivors by 1/(1-p)."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, h):
        if not self.training or self.p == 0:
            return h
        keep = torch.empty_like(h).bernoulli_(1 - self.p)
        return h * keep / (1 - self.p)


train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:1000], train_y[:1000]


def net(extra=nn.Identity):
    """784-256-256-10, with an extra() layer after each hidden ReLU: nothing yet."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256), nn.ReLU(), extra(),
        nn.Linear(256, 256), nn.ReLU(), extra(),
        nn.Linear(256, 10),
    )


def evaluate(model, images, labels):
    """Accuracy and mean cross-entropy, in evaluation mode."""
    model.eval()
    with torch.no_grad():
        out = model(images)
    model.train()
    return (out.argmax(1) == labels).float().mean().item(), F.cross_entropy(out, labels).item()


def train(extra=nn.Identity, epochs=50, seed=0, watch=False):
    """Adam at 0.001 in batches of 64 -> model, [(train acc, loss, test acc, loss)].

    Scores are taken after every epoch if watch is set, else after the last one."""
    torch.manual_seed(seed)
    model = net(extra)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(1000).split(64):
            images, labels = x[batch], y[batch]
            loss = F.cross_entropy(model(images), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if watch or epoch == epochs:
            history.append(evaluate(model, x, y) + evaluate(model, test_x, test_y))
    return model, history


def report(name, runs):
    """Means over seeds of the last epoch's scores, with the spread of the test scores."""
    train_acc, acc, loss = ([h[-1][i] for _, h in runs] for i in (0, 2, 3))
    print(f"{name:16s} train acc {statistics.mean(train_acc):.3f}"
          f"  test acc {statistics.mean(acc):.3f} +- {statistics.stdev(acc):.3f}"
          f"  test loss {statistics.mean(loss):.3f} +- {statistics.stdev(loss):.3f}")


model, _ = train(lambda: Dropout(0.5))
torch.manual_seed(1)
with torch.no_grad():
    model.eval()
    scaled = model(test_x).softmax(1)
    model.train()
    masked = torch.stack([model(test_x).softmax(1) for _ in range(100)])
runs = [("evaluation pass", scaled), ("one masked pass", masked[0])]
for name, probs in runs + [(f"mean of {k} masks", masked[:k].mean(0)) for k in (10, 50, 100)]:
    acc = (probs.argmax(1) == test_y).float().mean().item()
    loss = F.nll_loss(probs.log(), test_y).item()
    print(f"{name:20s} test acc {acc:.3f}  test loss {loss:.3f}")
