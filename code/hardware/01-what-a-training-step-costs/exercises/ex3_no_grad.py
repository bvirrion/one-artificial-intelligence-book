"""Exercise 3: SMALL's forward alone, with gradients recorded, under no_grad and under inference_mode."""
import torch
import torch.nn.functional as F
from common import make_step
from lab.base_model import SMALL
from lab.timing import interleave, ratio_interval

model, _, x, y = make_step(SMALL, 16, 64)


def plain():
    F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def no_grad():
    with torch.no_grad():
        plain()


def inference():
    with torch.inference_mode():
        plain()


runs = interleave({"recorded": plain, "no_grad": no_grad, "inference_mode": inference}, rounds=9)
for name, t in runs.items():
    est, lo, hi = ratio_interval(runs["recorded"], t)
    print(f"{name:15s} {t.median * 1e3:5.2f} ms  {est:.2f} of recorded [{lo:.2f}, {hi:.2f}]")
