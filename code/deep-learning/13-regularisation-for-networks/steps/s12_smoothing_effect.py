import statistics

import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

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


def train(extra=nn.Identity, epochs=50, seed=0, watch=False, smoothing=0.0):
    """Adam at 0.001 in batches of 64 -> model, [(train acc, loss, test acc, loss)].

    Scores are taken after every epoch if watch is set, else after the last one."""
    torch.manual_seed(seed)
    model = net(extra)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(1000).split(64):
            images, labels = x[batch], y[batch]
            loss = F.cross_entropy(model(images), labels, label_smoothing=smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if watch or epoch == epochs:
            history.append(evaluate(model, x, y) + evaluate(model, test_x, test_y))
    return model, history


def calibration(model, bins=10):
    """Mean confidence on the test set, and the expected calibration error over equal-width bins."""
    model.eval()
    with torch.no_grad():
        confidence, guess = model(test_x).softmax(1).max(1)
    model.train()
    right, which = (guess == test_y).float(), (confidence * bins).ceil().clamp(1, bins)
    gaps = [(which == b).float().mean() * (right[which == b].mean() - confidence[which == b].mean()).abs()
            for b in range(1, bins + 1) if (which == b).any()]
    return confidence.mean().item(), sum(gaps).item()


def report(name, runs):
    """Means over seeds of the last epoch's scores, with the spread of the test scores."""
    train_acc, acc, loss = ([h[-1][i] for _, h in runs] for i in (0, 2, 3))
    print(f"{name:16s} train acc {statistics.mean(train_acc):.3f}"
          f"  test acc {statistics.mean(acc):.3f} +- {statistics.stdev(acc):.3f}"
          f"  test loss {statistics.mean(loss):.3f} +- {statistics.stdev(loss):.3f}")


for smoothing in (0.0, 0.1, 0.2):
    runs = [train(seed=s, smoothing=smoothing) for s in range(5)]
    report(f"smoothing {smoothing}", runs)
    confidence, error = (statistics.mean(c) for c in zip(*(calibration(model) for model, _ in runs), strict=True))
    print(f"{'':16s} mean confidence {confidence:.3f}  expected calibration error {error:.3f}")
