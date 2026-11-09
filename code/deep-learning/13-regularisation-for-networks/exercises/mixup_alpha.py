"""Mixup at four more values of alpha: Zhang et al. found that large alpha underfits."""
import copy
import statistics

import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
val_x, val_y = train_x[50000:51000], train_y[50000:51000]


def evaluate(model, images, labels):
    model.eval()
    with torch.no_grad():
        out = model(images)
    model.train()
    return (out.argmax(1) == labels).float().mean().item(), F.cross_entropy(out, labels).item()


def train(p=0.0, p_input=0.0, epochs=50, seed=0, mix=0.0, patience=None, n=1000):
    """The chapter's network and loop, on the first n images; dropout p after each hidden ReLU, p_input on pixels."""
    torch.manual_seed(seed)
    x, y = train_x[:n], train_y[:n]
    hidden = (lambda: nn.Dropout(p)) if p else nn.Identity
    model = nn.Sequential(nn.Flatten(), nn.Dropout(p_input) if p_input else nn.Identity(),
                          nn.Linear(784, 256), nn.ReLU(), hidden(), nn.Linear(256, 256), nn.ReLU(), hidden(),
                          nn.Linear(256, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, epoch = (float("inf"), 0, None), 0
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(n).split(64):
            images, labels = x[batch], y[batch]
            if mix:
                share = torch.distributions.Beta(mix, mix).sample().item()
                partner = torch.randperm(len(labels))
                out = model(share * images + (1 - share) * images[partner])
                loss = share * F.cross_entropy(out, labels) + (1 - share) * F.cross_entropy(out, labels[partner])
            else:
                loss = F.cross_entropy(model(images), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if patience:
            val_loss = evaluate(model, val_x, val_y)[1]
            if val_loss < best[0]:
                best = (val_loss, epoch, copy.deepcopy(model.state_dict()))
            elif epoch - best[1] >= patience:
                break
    if patience:
        model.load_state_dict(best[2])
    return model, epoch, best[1]


def show(name, runs):
    """Mean train accuracy, and mean and spread of test accuracy and loss, over the runs' models."""
    train_acc = statistics.mean(evaluate(m, train_x[:1000], train_y[:1000])[0] for m, _, _ in runs)
    acc, loss = zip(*(evaluate(m, test_x, test_y) for m, _, _ in runs), strict=True)
    print(f"{name:18s} train acc {train_acc:.3f}  test acc {statistics.mean(acc):.3f} +- {statistics.stdev(acc):.3f}"
          f"  test loss {statistics.mean(loss):.3f} +- {statistics.stdev(loss):.3f}")


torch.manual_seed(0)
for alpha in (0.1, 0.4, 1.0, 2.0, 8.0):
    share = torch.distributions.Beta(alpha, alpha).sample((100_000,))
    print(f"alpha {alpha}: mean weight of the minor partner {torch.minimum(share, 1 - share).mean():.3f}")
for alpha in (0.1, 0.4, 2.0, 8.0):
    show(f"mixup {alpha}", [train(mix=alpha, seed=s) for s in range(5)])
