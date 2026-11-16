"""Caption pass rate by claim, position spread and saturation against the guidance scale,
with and without dynamic thresholding (s06_cfg, s07_threshold)."""
import csv

from _common import OUT
from s06_cfg import SCALES, measure
from s07_threshold import Thresholded

KEYS = ("count", "colour", "shape", "size", "place", "all")
for name, wrapped in (("guidance.csv", False), ("guidance_thresholded.csv", True)):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("scale", *KEYS, "spread", "saturated"))
        for scale in SCALES if not wrapped else (3.0, 5.0, 10.0):
            p, moved, saturated = measure(scale, wrap=Thresholded if wrapped else None)
            w.writerow((scale, *(f"{p[k]:.3f}" for k in KEYS), f"{moved:.2f}",
                        f"{saturated:.4f}"))
print("written")
