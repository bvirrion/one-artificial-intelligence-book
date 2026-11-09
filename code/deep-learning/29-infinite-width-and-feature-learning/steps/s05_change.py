import json
import math
from pathlib import Path

import torch
from lab.images import load_digits
from lab.runcache import atomic_json, cache_dir, fingerprint
from s01_kernel import circle, init, net
from s02_jacobian import ntk

STEPS = Path(__file__).parent
WIDTHS, SEEDS = (64, 256, 1_024, 4_096), (0, 1, 2)


def digits(n=100, test=False):
    """n digits as rows of 64 pixels scaled to |x|^2 = 64; target +1 for 5-9, -1 for 0-4."""
    train_x, train_y, test_x, test_y = load_digits()
    x, y = (test_x, test_y) if test else (train_x, train_y)
    x = x[:n].flatten(1).double()
    return x / x.norm(dim=1, keepdim=True) * 8, (y[:n] >= 5).double() * 2 - 1


def train(p, x, y, lr=1.0, steps=1_000):
    """Full-batch gradient descent on half the mean squared error."""
    p = {k: v.clone() for k, v in p.items()}
    for _ in range(steps):
        q = {k: v.requires_grad_() for k, v in p.items()}
        loss = 0.5 * ((net(q, x) - y) ** 2).mean()
        grads = torch.autograd.grad(loss, list(q.values()))
        p = {k: (v - lr * g).detach() for (k, v), g in zip(q.items(), grads, strict=True)}
    return p


def change(width, x, y, seed):
    """||Theta_after - Theta_before||_F / ||Theta_before||_F on the training points."""
    p = init(width, d=x.shape[1], seed=seed)
    before, after = ntk(p, x), ntk(train(p, x, y), x)
    return ((after - before).norm() / before.norm()).item()


def datasets():
    t = torch.linspace(0, 2 * math.pi, 31)[:-1]
    return {"circle": (circle(30), torch.sin(2 * t)), "digits": digits()}


def table(name):
    """The relative change at every width and seed for one data set, in the lab cache."""
    files = [STEPS / f for f in ("s01_kernel.py", "s02_jacobian.py", "s05_change.py")]
    path = cache_dir() / f"dl29-change-{name}-{fingerprint(*files, WIDTHS, SEEDS)}.json"
    if not path.exists():
        x, y = datasets()[name]
        atomic_json([[change(w, x, y, s) for s in SEEDS] for w in WIDTHS], path)
    return json.loads(path.read_text())


if __name__ == "__main__":
    for name in ("circle", "digits"):
        rows = table(name)
        print(f"{name}: relative change of the kernel, seeds 0, 1, 2")
        for w, row in zip(WIDTHS, rows, strict=True):
            print(f"{w:7,d}  " + "  ".join(f"{c:.4f}" for c in row))
        logs = torch.tensor(rows).log()
        fit = [(logs[-1, s] - logs[0, s]).item() / math.log(64) for s in range(3)]
        print("  slope from 64 to 4,096, per seed: " + ", ".join(f"{f:+.2f}" for f in fit))
