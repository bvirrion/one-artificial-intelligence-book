"""Ch. 26's learned stepper: one network, applied at every site of the ring, that reads the
five values around a site and predicts its change over one step of 0.05 (six hours). The
same weights everywhere, as the equations are the same everywhere.

    training_runs() -> (401, 50, 40): 50 runs of 20 time units, every 0.05 (the training set)
    test_runs(n=100, steps=40) -> (steps + 1, n, 40): starts from other seeds, the test set
    Stepper(): forward(x) -> x one step later, for x of shape (..., 40)
    trained(unroll=1, steps=8000) -> Stepper (cached): unroll is the number of steps the
        loss follows the stepper's own forecast for (1: one-step training)
    forecast(step, x0, leads) -> (len(leads), ...) states at each lead, in steps
"""
import json
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
import torch
from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l96  # noqa: E402

SOURCES = (Path(__file__), Path(l96.__file__))
MEAN, SPREAD, SCALE = 2.3, 3.6, 10.0                     # inputs normalised; output scaled


@cache
def training_runs():
    return l96.run(l96.attractor(0, 50), 400)


def test_runs(n=100, steps=40):
    return l96.run(l96.attractor(99, n), steps)


class Stepper(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                 nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        near = torch.stack([torch.roll(x, s, -1) for s in (2, 1, 0, -1, -2)], -1)
        return x + l96.DT * SCALE * self.net((near - MEAN) / SPREAD)[..., 0]


def _fit(settings):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    runs = torch.tensor(training_runs(), dtype=torch.float32)
    unroll, steps = settings["unroll"], settings["steps"]
    torch.manual_seed(0)
    model, g = Stepper(), torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        t = torch.randint(0, len(runs) - unroll, (128,), generator=g)
        r = torch.randint(0, runs.shape[1], (128,), generator=g)
        x, loss = runs[t, r], 0.0
        for k in range(1, unroll + 1):                  # follow its own forecast
            x = model(x)
            loss = loss + ((x - runs[t + k, r]) ** 2).mean() / unroll
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    stem = _stem(settings)
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({"seconds": time.perf_counter() - begin, "loss": float(loss.detach())},
                cache_dir() / f"{stem}.json")


def _stem(settings):
    return "vrs-l96step-" + fingerprint(*SOURCES, sorted(settings.items()), torch.__version__)


def trained(unroll=1, steps=8000):
    settings = {"unroll": unroll, "steps": steps}
    stem = _stem(settings)
    cache_ = cached_run(stem, [sys.executable, __file__, json.dumps(settings)])
    model = Stepper()
    model.load_state_dict(torch.load(cache_ / f"{stem}.pt", weights_only=True))
    model.report = json.loads((cache_ / f"{stem}.json").read_text(encoding="utf8"))
    return model.eval()


def forecast(step, x0, leads):
    """Apply `step` (a function of a numpy state) repeatedly; keep the states at `leads`."""
    x, out = np.asarray(x0, float), []
    for k in range(1, max(leads) + 1):
        x = step(x)
        if k in leads:
            out.append(x)
    return np.stack(out)


def as_function(model):
    def step(x):
        with torch.no_grad():
            return model(torch.tensor(x, dtype=torch.float32)).double().numpy()
    return step


if __name__ == "__main__":
    _fit(json.loads(sys.argv[1]))
