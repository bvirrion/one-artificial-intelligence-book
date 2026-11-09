"""The label curve of chapter 21: accuracy on the target task against the number of labelled images.

Run by lab.runcache.cached_run, never by hand: python curve_task.py SOURCE_STEM STEM writes STEM.json into
the lab cache. For n labelled images and three seeds (which images, and the order of batches), it scores
a linear probe on pixels, a linear probe on the source network's features, fine-tuning (head 1e-2,
backbone 1e-4) and training from scratch (1e-3), each network for a fixed number of steps of 32 images.
"""
import json
import sys
import time

import torch
from lab.images import load_fashion, on_canvas
from lab.nets import small_resnet
from lab.runcache import atomic_json, cache_dir
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

LABELS = (30, 100, 300, 1000, 3000)
SEEDS = (0, 1, 2)


def target_task(mean, std):
    train_x, train_y, test_x, test_y = load_fashion()
    keep, keep_test = train_y >= 5, test_y >= 5
    x = (on_canvas(train_x[keep], 40, seed=3) - mean) / std
    return x, train_y[keep] - 5, (on_canvas(test_x[keep_test], 40, seed=4) - mean) / std, test_y[keep_test] - 5


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        pairs = zip(x.split(500), y.split(500), strict=True)
        return sum((model(a).argmax(1) == b).sum().item() for a, b in pairs) / len(y)


def fit(model, opt, x, y, steps, seed):
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        batch = torch.randint(len(y), (32,), generator=g)
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()


def features(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model[:-1](chunk) for chunk in x.split(500)])


def probe(train, y, test, test_y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(train, y).score(test, test_y)


def main(source_stem, stem):
    report = json.loads((cache_dir() / f"{source_stem}.json").read_text())
    weights = torch.load(cache_dir() / f"{source_stem}.pt", weights_only=True)

    def pretrained():
        model = small_resnet(1, num_classes=5)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert missing == ["8.weight", "8.bias"] and unexpected == []
        return model

    x_all, y_all, test_x, test_y = target_task(report["mean"], report["std"])
    test_features = features(pretrained(), test_x)
    rows = []
    for n in LABELS:
        for seed in SEEDS:
            start = time.perf_counter()
            pick = torch.randperm(len(y_all), generator=torch.Generator().manual_seed(100 + seed))[:n]
            x, y = x_all[pick], y_all[pick]
            row = {"n": n, "seed": seed,
                   "pixels": probe(x.flatten(1), y, test_x.flatten(1), test_y),
                   "probe": probe(features(pretrained(), x), y, test_features, test_y)}
            torch.manual_seed(seed)
            model = pretrained()
            fit(model, torch.optim.Adam([{"params": model[-1].parameters(), "lr": 1e-2},
                                         {"params": model[:-1].parameters(), "lr": 1e-4}]), x, y, 300, seed)
            row["fine_tune"] = accuracy(model, test_x, test_y)
            for steps in (300, 1000):
                torch.manual_seed(seed)
                model = small_resnet(1, num_classes=5)
                fit(model, torch.optim.Adam(model.parameters(), lr=1e-3), x, y, steps, seed)
                row[f"scratch_{steps}"] = accuracy(model, test_x, test_y)
            row["seconds"] = time.perf_counter() - start
            rows.append(row)
            print(row, flush=True)
    atomic_json({"source": source_stem, "rows": rows}, cache_dir() / f"{stem}.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
