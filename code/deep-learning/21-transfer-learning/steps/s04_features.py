import json
import sys
from pathlib import Path

import torch
from lab.images import load_fashion, on_canvas
from lab.nets import small_resnet
from lab.runcache import cached_run, fingerprint
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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


def features(model, x):
    """The 64 numbers the head would read, in eval mode: the backbone as a fixed function."""
    model.eval()
    with torch.no_grad():
        return torch.cat([model[:-1](chunk) for chunk in x.split(500)])


x, y, test_x, test_y = target_task(report["mean"], report["std"])
torch.manual_seed(0)
untrained, source = small_resnet(1, num_classes=5), pretrained()  # built once, used twice
encoders = {"pixels": lambda x: x.flatten(1),
            "untrained network": lambda x: features(untrained, x),
            "pretrained network": lambda x: features(source, x)}
for name, encode in encoders.items():
    train, test = encode(x[:1000]), encode(test_x)
    scores = []
    for n in (100, 1000):
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        scores.append(probe.fit(train[:n], y[:n]).score(test, test_y))
    print(f"{name:18s} ({train.shape[1]:3d} features): {scores[0]:.3f} with 100 labels,"
          f" {scores[1]:.3f} with 1000")
