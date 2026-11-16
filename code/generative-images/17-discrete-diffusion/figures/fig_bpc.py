"""Bits per character on the training batches, per 250 steps, of the masked diffusion model
(its bound) and of the autoregressive model (its loss)."""
import csv
import math

from _common import OUT
from s06_text import text_model
from s07_text_bound import CHARS, ar_model

masked, ar = text_model()[1], ar_model()[1]
with open(OUT / "bpc.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "masked", "ar"])
    for i, (m, a) in enumerate(zip(masked, ar, strict=True)):
        w.writerow([250 * i + 125] + [f"{v / math.log(2) / CHARS:.4f}" for v in (m, a)])
print("written")
