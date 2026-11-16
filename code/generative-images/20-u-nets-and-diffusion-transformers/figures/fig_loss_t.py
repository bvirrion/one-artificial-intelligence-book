"""The v loss on 2,000 held-out images in ten bands of steps, for the three small U-Nets."""
import csv

from _common import OUT
from lab.images import load_fashion
from s03_no_skip import loss_by_t, tiny

BANDS = tuple((10 * i + 1, 10 * i + 10) for i in range(10))
x0 = load_fashion()[2][:2000] * 2 - 1
names = ("tiny-skips", "tiny-no-skips", "tiny-time-channel")
curves = {n: loss_by_t(tiny(n)[0], x0, BANDS) for n in names}
with open(OUT / "loss_t.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["centre", "skips", "noskips", "channel"])
    for i, (lo, hi) in enumerate(BANDS):
        w.writerow([(lo + hi) / 2] + [f"{curves[n][i]:.5f}" for n in names])
print("written")
