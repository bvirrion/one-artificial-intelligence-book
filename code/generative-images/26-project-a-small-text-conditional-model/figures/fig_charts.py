"""Pass rates by caption part against the guidance scale, from the captured output of s06."""
import csv

from _common import OUT, table

GRADED = ("count", "colour", "shape", "size", "place", "all")  # lab.scenes.grade's order
pattern = r"scale +([\d.]+): " + ", ".join(rf"{p} ([\d.]+)" for p in GRADED)
with open(OUT / "guidance.csv", "w", newline="") as f:
    csv.writer(f).writerows([("scale", *GRADED), *table("s06_guidance", pattern)])
print("written")
