"""Edit success and change outside the object by strength, read from s03's output; the
inversion error by guidance scale, from s05's."""
import csv
import re

from _common import HERE, OUT


def table(step, pattern):
    return re.findall(pattern, (HERE / "outputs" / f"{step}.txt").read_text())


rows = table("s03_strength", r"\n +([\d.]+) +([\d.]+) +([\d.]+) +([\d.]+) +([\d.]+)")
with open(OUT / "tradeoff.csv", "w", newline="") as f:
    csv.writer(f).writerows([("strength", "colour", "caption", "outside", "exact"), *rows])
rows = table("s05_invert_cfg", r"guidance +([\d.]+): mean error ([\d.]+), pixels off by over"
             r" 0.1 +([\d.]+)%, inverted noise std ([\d.]+)")
with open(OUT / "inversion.csv", "w", newline="") as f:
    csv.writer(f).writerows([("scale", "error", "off", "std"), *rows])
print("written")
