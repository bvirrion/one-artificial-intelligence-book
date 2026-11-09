import json
import sys
from pathlib import Path

import torch
from lab.images import load_fashion, on_canvas
from lab.nets import small_resnet
from lab.runcache import cached_run, fingerprint
from torch.nn import functional as F

CHAPTER = Path(__file__).resolve().parents[1]
script = CHAPTER / "source_task.py"
stem = f"dl21-source-40-{fingerprint(script)}"  # a new run whenever the script changes
cache = cached_run(stem, [sys.executable, str(script), stem, "40"])  # four minutes, once
report = json.loads((cache / f"{stem}.json").read_text())
weights = torch.load(cache / f"{stem}.pt", weights_only=True)  # tensors only: no code runs


def pretrained():
    """The source backbone under a new head: the head is the only part that may be missing."""
    model = small_resnet(1, num_classes=5)  # the target task has five classes too
    missing, unexpected = model.load_state_dict(weights, strict=False)
    assert missing == ["8.weight", "8.bias"] and unexpected == [], (missing, unexpected)
    return model


def target_task(mean, std):
    """Classes 5-9 as 0-4 on the canvas, scaled as the source; the first n are labelled."""
    train_x, train_y, test_x, test_y = load_fashion()
    keep, keep_test = train_y >= 5, test_y >= 5
    order = torch.randperm(int(keep.sum()), generator=torch.Generator().manual_seed(0))
    x = (on_canvas(train_x[keep][order], 40, seed=3) - mean) / std
    test_x = (on_canvas(test_x[keep_test], 40, seed=4) - mean) / std
    return x, train_y[keep][order] - 5, test_x, test_y[keep_test] - 5


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pairs = zip(x.split(500), y.split(500), strict=True)
        right = sum((model(a).argmax(1) == b).sum().item() for a, b in pairs)
    return right / len(y)


def train(model, opt, x, y, epochs=10, frozen=None):
    """Batches of 32 for some epochs; a part named frozen stays in eval mode."""
    g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        model.train()
        if frozen is not None:
            frozen.eval()  # so its batch norm keeps its running statistics
        for batch in torch.randperm(len(y), generator=g).split(32):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return accuracy(model, test_x, test_y)


x, y, test_x, test_y = target_task(report["mean"], report["std"])
x, y = x[:1000], y[:1000]
torch.manual_seed(0)
model = pretrained()
backbone = model[:-1]
backbone.requires_grad_(False)
before = {k: v.clone() for k, v in model.state_dict().items()}
score = train(model, torch.optim.Adam(model[-1].parameters(), lr=0.1), x, y)  # no frozen=
changed = [k for k, v in model.state_dict().items() if not torch.equal(v, before[k])]
print(f"frozen backbone left in training mode, head trained: {score:.3f}")
print(f"entries of the state dict that changed: {len(changed)}, such as")
print(" ", "\n  ".join(changed[:3] + changed[-2:]))
