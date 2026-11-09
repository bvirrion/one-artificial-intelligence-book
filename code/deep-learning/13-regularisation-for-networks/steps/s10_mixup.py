import statistics

import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:1000], train_y[:1000]


def shift(images, most=2):
    """Move each image by up to `most` pixels each way, filling with zeros: pad, then crop."""
    n, _, h, w = images.shape
    padded = F.pad(images, (most, most, most, most))
    dy, dx = torch.randint(0, 2 * most + 1, (2, n))
    return torch.stack([padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(n)])


def flip(images):
    """Mirror each image left to right with probability 1/2."""
    return torch.where(torch.rand(len(images), 1, 1, 1) < 0.5, images.flip(3), images)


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


def train(extra=nn.Identity, epochs=50, seed=0, watch=False, augment=None, mix=0.0):
    """Adam at 0.001 in batches of 64 -> model, [(train acc, loss, test acc, loss)].

    Scores are taken after every epoch if watch is set, else after the last one."""
    torch.manual_seed(seed)
    model = net(extra)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(1000).split(64):
            images, labels = x[batch], y[batch]
            if augment:
                images = augment(images)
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
        if watch or epoch == epochs:
            history.append(evaluate(model, x, y) + evaluate(model, test_x, test_y))
    return model, history


def report(name, runs):
    """Means over seeds of the last epoch's scores, with the spread of the test scores."""
    train_acc, acc, loss = ([h[-1][i] for _, h in runs] for i in (0, 2, 3))
    print(f"{name:16s} train acc {statistics.mean(train_acc):.3f}"
          f"  test acc {statistics.mean(acc):.3f} +- {statistics.stdev(acc):.3f}"
          f"  test loss {statistics.mean(loss):.3f} +- {statistics.stdev(loss):.3f}")


for alpha in (0.2, 1.0):
    report(f"mixup {alpha}", [train(seed=s, mix=alpha) for s in range(5)])
