"""Measured data for the leak chart: resident memory against step for the two evaluation loops.

Not run by tools/figdata.sh, as its digits depend on the machine and on its load.
"""
import csv
import platform
import resource
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize() / 2**20


def run(keep):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
    x, y = torch.randn(64, 64), torch.randint(0, 10, (64,))
    total, base, trace = 0.0, rss(), []
    for step in range(6001):
        loss = nn.functional.cross_entropy(model(x), y)
        total = total + (loss if keep else loss.item())
        if step % 200 == 0:
            trace.append((step, rss() - base))
    del total, loss
    return trace


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    item = run(False)
    leak = run(True)
    with (OUT / "measured_rss.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["step", "item", "leak"])
        for (s, a), (_, b) in zip(item, leak, strict=True):
            out.writerow([s, f"{a:.1f}", f"{b:.1f}"])
    (OUT / "measured_rss.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; torch {torch.__version__}\n", encoding="utf8")


if __name__ == "__main__":
    main()
