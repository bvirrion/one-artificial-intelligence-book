"""The weekend problem: the area under each schedule of the chapter, and where each spends it."""
import math

from lab.schedules import warmup_cosine

EPOCH, TOTAL = 157, 1570
SCHEDULES = {
    "constant 0.03": lambda step: 0.03,
    "step decay from 0.1": lambda step: 0.1 * 0.3 ** (step // (3 * EPOCH)),
    "cosine from 0.1": lambda step: 0.05 * (1 + math.cos(math.pi * step / TOTAL)),
    "warmup + cosine": lambda step: warmup_cosine(step, TOTAL, EPOCH, 0.1),
    "intended, per epoch": lambda step: warmup_cosine(step // EPOCH, 10, 1, 0.1),
    "bug, per batch": lambda step: warmup_cosine(step, 10, 1, 0.1),
    "scheduler never stepped": lambda step: warmup_cosine(0, TOTAL, EPOCH, 0.1),
}
print("schedule                  area   first epoch   epochs 2-5   epochs 6-10")
for name, lr_at in SCHEDULES.items():
    rates = [lr_at(step) for step in range(TOTAL)]
    area = sum(rates)
    parts = [sum(rates[:EPOCH]), sum(rates[EPOCH:5 * EPOCH]), sum(rates[5 * EPOCH:])]
    print(f"{name:24s} {area:6.2f}   " + "   ".join(f"{p / area:10.3f}" for p in parts))
intended = sum(warmup_cosine(step // EPOCH, 10, 1, 0.1) for step in range(TOTAL))
bug = sum(warmup_cosine(step, 10, 1, 0.1) for step in range(TOTAL))
print(f"bug area / intended area: {bug / intended:.4f}")
