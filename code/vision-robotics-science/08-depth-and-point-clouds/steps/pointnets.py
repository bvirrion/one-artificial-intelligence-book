"""Ch. 8's point-cloud classifiers, trained on 2,000 clouds of shapes.py.

    OrderedMLP: one MLP over the 128 points written one after the other, 384 numbers
    PointNet(pool="max"|"mean"|"sum"): the same small MLP on every point, a pooling over the
        points, then a classifier
    trained(net, pool="max", seed=0) -> model with .history, .seconds
    accuracy(model, clouds, labels)
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shapes  # noqa: E402

CLASSES = len(shapes.SHAPES)


class OrderedMLP(nn.Module):
    def __init__(self, points=128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * points, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, CLASSES))

    def forward(self, x):                                     # x: (batch, points, 3)
        return self.net(x)


class PointNet(nn.Module):
    def __init__(self, pool="max"):
        super().__init__()
        self.pool = pool
        self.point = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                                   nn.Linear(128, 256), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, CLASSES))

    def features(self, x):
        return self.point(x)                                  # (batch, points, 256)

    def forward(self, x):
        h = self.features(x)
        g = {"max": lambda: h.max(1).values, "mean": lambda: h.mean(1),
             "sum": lambda: h.sum(1)}[self.pool]()
        return self.head(g)


def accuracy(model, x, y):
    with torch.no_grad():
        return float((model(torch.as_tensor(x)).argmax(1).numpy() == y).mean())


def _make(settings):
    return OrderedMLP() if settings["net"] == "mlp" else PointNet(settings["pool"])


def _stem(settings):
    key = fingerprint(Path(__file__), Path(shapes.__file__), sorted(settings.items()),
                      torch.__version__)
    return f"vrs-points-{settings['net']}-{settings['pool']}-{key}"


def _train(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    x, y = (torch.tensor(a) for a in shapes.clouds(2000, seed=1))
    test_x, test_y = shapes.clouds(500, seed=2)
    torch.manual_seed(settings["seed"])
    model = _make(settings)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = torch.Generator().manual_seed(settings["seed"])
    history = []
    for step in range(1, 2001):
        i = torch.randint(0, len(x), (64,), generator=batches)
        loss = F.cross_entropy(model(x[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            model.eval()
            history.append([step, loss.item(), accuracy(model, test_x, test_y)])
            model.train()
    seconds = time.perf_counter() - begin
    report = {"settings": settings, "history": history, "seconds": seconds}
    atomic_save(model.state_dict(), cache_dir() / f"{_stem(settings)}.pt")
    atomic_json(report, cache_dir() / f"{_stem(settings)}.json")


def trained(net="pointnet", pool="max", seed=0):
    settings = {"net": net, "pool": pool, "seed": seed}
    stem = _stem(settings)
    cache = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = _make(settings)
    model.load_state_dict(torch.load(cache / f"{stem}.pt", weights_only=True))
    report = json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
    model.history, model.seconds = report["history"], report["seconds"]
    return model.eval()


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
