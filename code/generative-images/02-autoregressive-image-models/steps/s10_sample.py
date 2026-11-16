import time

import torch
from s01_sequence import digits
from s05_train import train
from s06_centre import sample
from s09_gated import GatedPixelCNN
from torch.nn import functional as F


def timed(fn, repeats=5):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


if __name__ == "__main__":
    tr, *_ = digits()
    model = train(GatedPixelCNN(), tr)
    x = tr[:64]

    def step():  # what one training step costs: forward, loss, backward
        F.cross_entropy(model(x), x[:, 0]).backward()

    t_train = timed(step)
    with torch.no_grad():
        t_pass = timed(lambda: model(x))
    t_sample = timed(lambda: sample(model, 64, torch.Generator().manual_seed(0)), repeats=2)
    print(f"64 digits: one training step {1000 * t_train:.1f} ms,"
          f" one forward pass {1000 * t_pass:.1f} ms")
    print(f"sampling 64 digits: 64 forward passes, {1000 * t_sample:.0f} ms,"
          f" {t_sample / t_train:.0f} training steps' worth")
