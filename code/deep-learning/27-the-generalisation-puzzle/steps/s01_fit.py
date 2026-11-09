import json
from pathlib import Path

import torch
from lab.images import load_fashion
from lab.runcache import atomic_json, cache_dir, fingerprint
from torch import nn


def data(n=2_000):
    """The first n Fashion-MNIST training images as rows of 784 pixels; the 10,000 test."""
    train_x, train_y, test_x, test_y = load_fashion()
    return train_x[:n].flatten(1), train_y[:n], test_x.flatten(1), test_y


x, y, test_x, test_y = data()


def mlp(width=512, outputs=10, dropout=0.0, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(784, width), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(width, outputs))


def corrupt(labels, fraction, seed=1):
    """Each label replaced, with probability `fraction`, by a class drawn uniformly."""
    g = torch.Generator().manual_seed(seed)
    drawn = torch.randint(10, labels.shape, generator=g)
    return torch.where(torch.rand(labels.shape, generator=g) < fraction, drawn, labels)


def accuracy(model, inputs, labels):
    model.eval()
    with torch.no_grad():
        return (model(inputs).argmax(1) == labels).float().mean().item()


def fit(model, labels, decay=0.0, augment=None, cap=600, seed=0):
    """Adam in batches of 100 until every training label is fitted, or `cap` epochs."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=decay)
    g, history = torch.Generator().manual_seed(seed), []
    while len(history) < cap and (not history or history[-1]["train"] < 1.0):
        model.train()
        losses = []
        for idx in torch.randperm(len(x), generator=g).split(100):
            inputs = x[idx] if augment is None else augment(x[idx], g)
            loss = nn.functional.cross_entropy(model(inputs), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        train, test = accuracy(model, x, labels), accuracy(model, test_x, test_y)
        history.append({"loss": sum(losses) / len(losses), "train": train, "test": test})
    return history


def shifted(batch, pixels, g):
    """Each 28x28 image moved by up to `pixels` in each direction, zeros coming in."""
    images = nn.functional.pad(batch.view(-1, 28, 28), [pixels] * 4)
    dr, dc = torch.randint(2 * pixels + 1, (2, len(batch)), generator=g).tolist()
    moved = [im[r:r + 28, c:c + 28] for im, r, c in zip(images, dr, dc, strict=True)]
    return torch.stack(moved).flatten(1)


def run(noise=0.0, dropout=0.0, decay=0.0, shift=0, cap=600):
    """One fit, kept in the lab cache: its history, epoch by epoch."""
    config = dict(noise=noise, dropout=dropout, decay=decay, shift=shift, cap=cap)
    path = cache_dir() / f"dl27-{fingerprint(Path(__file__), sorted(config.items()))}.json"
    if not path.exists():
        augment = None if shift == 0 else lambda b, g: shifted(b, shift, g)
        history = fit(mlp(dropout=dropout), corrupt(y, noise), decay, augment, cap)
        atomic_json(history, path)
    return json.loads(path.read_text())


if __name__ == "__main__":
    size = sum(p.numel() for p in mlp().parameters())
    print(f"{size:,} parameters, {len(x):,} training images, {len(test_x):,} test images")
    history = run()
    print(f"true labels: every training image right after {len(history)} epochs, "
          f"test accuracy {history[-1]['test']:.3f}")
