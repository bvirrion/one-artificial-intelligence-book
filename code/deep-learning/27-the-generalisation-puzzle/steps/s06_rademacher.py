import json
import math
from pathlib import Path

import torch
from lab.runcache import atomic_json, cache_dir, fingerprint
from s01_fit import accuracy, fit, mlp, test_x, test_y, x, y
from torch import nn

STEP = Path(__file__)


def signs(seed):
    """Rademacher signs, as classes 0 and 1."""
    return torch.randint(2, (len(x),), generator=torch.Generator().manual_seed(seed))


def model(kind):
    torch.manual_seed(0)
    return mlp(outputs=2) if kind == "network" else nn.Linear(784, 2)


def fitted(kind, labels):
    """Training and test accuracy of one fit, kept in the lab cache."""
    key = fingerprint(STEP, STEP.parent / "s01_fit.py", kind, labels.tolist())
    path = cache_dir() / f"dl27-rad-{key}.json"
    if not path.exists():
        m = model(kind)
        fit(m, labels)
        task = (test_y >= 5).long()  # the real task below, on the test images
        atomic_json([accuracy(m, x, labels), accuracy(m, test_x, task)], path)
    return json.loads(path.read_text())


if __name__ == "__main__":
    slack = 3 * math.sqrt(math.log(2 / 0.05) / (2 * len(x)))  # Mohri et al., (3.18)
    print("model     fit to signs, 3 draws   R estimate   bound on gap   train  test   gap")
    for kind in ("network", "linear"):
        fits = [fitted(kind, signs(seed))[0] for seed in (10, 11, 12)]
        rademacher = sum(2 * a - 1 for a in fits) / 3  # (1/n) sum sigma_i h(x_i) = 2 acc - 1
        train, test = fitted(kind, (y >= 5).long())  # a real task: classes 5-9 against 0-4
        print(f"{kind:10s}" + " ".join(f"{a:.3f}" for a in fits) + f"{rademacher:15.3f}"
              + f"{rademacher + slack:15.3f}{train:8.3f}{test:6.3f}{train - test:6.3f}")
    print(f"the confidence term 3 sqrt(ln(2/0.05) / 4,000) is {slack:.3f}")
