"""Test accuracy and test loss of every seed for each cure of the chapter, as in s01, s03, s07, s10, s12, s13 and s16.

Also the curves of seed 0 without a regulariser and with dropout 0.5 (s01 and s03, watched), and the test confidences
of seed 0 with and without label smoothing (s12).
"""
import copy
import csv
from pathlib import Path

import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:1000], train_y[:1000]
val_x, val_y = train_x[50000:51000], train_y[50000:51000]


def shift(images, most=2):
    n, _, h, w = images.shape
    padded = F.pad(images, (most, most, most, most))
    dy, dx = torch.randint(0, 2 * most + 1, (2, n))
    return torch.stack([padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(n)])


def evaluate(model, images, labels):
    model.eval()
    with torch.no_grad():
        out = model(images)
    model.train()
    return (out.argmax(1) == labels).float().mean().item(), F.cross_entropy(out, labels).item()


def train(p=0.0, epochs=50, seed=0, watch=False, augment=None, mix=0.0, smoothing=0.0, patience=None):
    """The chapter's training function with every cure as an option (dropout as nn.Dropout, equal at a seed)."""
    torch.manual_seed(seed)
    extra = (lambda: nn.Dropout(p)) if p else nn.Identity
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), extra(),
                          nn.Linear(256, 256), nn.ReLU(), extra(), nn.Linear(256, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history, best = [], (float("inf"), 0, None)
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
                loss = F.cross_entropy(model(images), labels, label_smoothing=smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if watch:
            history.append(evaluate(model, x, y) + evaluate(model, test_x, test_y))
        if patience:
            val_loss = evaluate(model, val_x, val_y)[1]
            if val_loss < best[0]:
                best = (val_loss, epoch, copy.deepcopy(model.state_dict()))
            elif epoch - best[1] >= patience:
                break
    if patience:
        model.load_state_dict(best[2])
    return model, history


CURES = {
    "none": {},
    "dropout 0.5": {"p": 0.5},
    "shift": {"augment": shift},
    "mixup 1.0": {"mix": 1.0},
    "smoothing 0.1": {"smoothing": 0.1},
    "early stopping": {"epochs": 100, "patience": 5},
    "all three": {"p": 0.5, "smoothing": 0.1, "epochs": 100, "patience": 5},
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "compare.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["row", "cure", "seed", "test_acc", "test_loss"])
        for row, (name, options) in enumerate(CURES.items()):
            for seed in range(5):
                model, _ = train(seed=seed, **options)
                acc, loss = evaluate(model, test_x, test_y)
                out.writerow([row, name, seed, f"{acc:.4f}", f"{loss:.4f}"])
    curves = [train(watch=True)[1], train(p=0.5, watch=True)[1]]
    with (OUT / "curves.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["epoch", "base_train_acc", "base_test_acc", "base_test_loss",
                      "drop_train_acc", "drop_test_acc", "drop_test_loss"])
        for epoch, (a, b) in enumerate(zip(*curves, strict=True), start=1):
            out.writerow([epoch, *(f"{v:.4f}" for v in (a[0], a[2], a[3], b[0], b[2], b[3]))])
    bins = torch.linspace(0, 1, 21)
    with (OUT / "confidence.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["low", "none", "smoothing_0.1"])
        shares = []
        for smoothing in (0.0, 0.1):
            model, _ = train(smoothing=smoothing)
            model.eval()
            with torch.no_grad():
                confidence = model(test_x).softmax(1).max(1).values
            shares.append(torch.histc(confidence, bins=20, min=0, max=1) / len(confidence))
        for i in range(20):
            out.writerow([f"{bins[i]:.2f}", f"{shares[0][i]:.4f}", f"{shares[1][i]:.4f}"])
        out.writerow(["1.00", f"{shares[0][19]:.4f}", f"{shares[1][19]:.4f}"])  # closes the last bar of ybar interval


if __name__ == "__main__":
    main()
