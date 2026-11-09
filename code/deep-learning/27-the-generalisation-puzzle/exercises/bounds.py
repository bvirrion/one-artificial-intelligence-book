"""Weekend problem: the VC bound and the Rademacher bound for three networks, against the
gap measured on classes 5-9 against 0-4."""
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.runcache import atomic_json, cache_dir, fingerprint  # noqa: E402
from s01_fit import accuracy, fit, test_x, test_y, x, y  # noqa: E402
from s05_vc import need, vc_bound  # noqa: E402
from s06_rademacher import signs  # noqa: E402

STEPS = Path(__file__).resolve().parents[1] / "steps"
NETWORKS = ((16,), (512,), (512, 512))


def network(widths):
    torch.manual_seed(0)
    layers, last = [], 784
    for width in widths:
        layers += [nn.Linear(last, width), nn.ReLU()]
        last = width
    return nn.Sequential(*layers, nn.Linear(last, 2))


def fitted(widths, labels):
    """Epochs, training accuracy, and test accuracy on the real task; kept in the lab cache."""
    key = fingerprint(Path(__file__), STEPS / "s01_fit.py", widths, labels.tolist())
    path = cache_dir() / f"dl27-exercise-{key}.json"
    if not path.exists():
        model = network(widths)
        history = fit(model, labels)
        atomic_json([len(history), accuracy(model, x, labels),
                     accuracy(model, test_x, (test_y >= 5).long())], path)
    return json.loads(path.read_text())


if __name__ == "__main__":
    slack = 3 * math.sqrt(math.log(2 / 0.05) / (2 * len(x)))
    print("widths       W     VC dim at most   n for eps 1   fits to signs        R    bound"
          "   train   test    gap")
    for widths in NETWORKS:
        w, d = vc_bound(widths)
        fits = [fitted(widths, signs(seed))[1] for seed in (10, 11, 12)]
        r = sum(2 * a - 1 for a in fits) / 3
        _, train, test = fitted(widths, (y >= 5).long())
        print(f"{str(widths):11s}{w:8,d}{d:15,.0f}{need(d, 1.0):14.3g}  "
              + " ".join(f"{a:.3f}" for a in fits)
              + f"{r:7.3f}{r + slack:8.3f}{train:8.3f}{test:7.3f}{train - test:7.3f}")
    print("epochs to fit the signs:", {str(w): [fitted(w, signs(s))[0] for s in (10, 11, 12)]
                                       for w in NETWORKS})
