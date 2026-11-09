"""Five schedules over 1,570 steps, and the per-batch bug against its intended schedule over the first 400 steps."""
import csv
import math
from pathlib import Path

from lab.schedules import warmup_cosine

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/12-learning-rate-schedules"
TOTAL, EPOCH = 1570, 157


def sgdr(step, lr=0.1, first=TOTAL / 7):
    length = first
    while step >= length:
        step, length = step - length, 2 * length
    return 0.5 * lr * (1 + math.cos(math.pi * step / length))


def one_cycle(step, lr=0.1, rise=0.3):
    if step < rise * TOTAL:
        return lr / 25 + (lr - lr / 25) * step / (rise * TOTAL)
    return 0.5 * lr * (1 + math.cos(math.pi * (step - rise * TOTAL) / ((1 - rise) * TOTAL)))


with open(OUT / "schedules.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "step_decay", "cosine", "warmup_cosine", "restarts", "one_cycle"])
    for step in range(0, TOTAL, 5):
        decay, cosine = 0.1 * 0.3 ** (step // (3 * EPOCH)), 0.05 * (1 + math.cos(math.pi * step / TOTAL))
        w.writerow([step, f"{decay:.5f}", f"{cosine:.5f}",
                    f"{warmup_cosine(step, TOTAL, EPOCH, 0.1):.5f}", f"{sgdr(step):.5f}", f"{one_cycle(step):.5f}"])
with open(OUT / "bug.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "intended", "used"])
    for step in range(0, 400):
        w.writerow([step, f"{warmup_cosine(step // EPOCH, 10, 1, 0.1):.5f}", f"{warmup_cosine(step, 10, 1, 0.1):.5f}"])
