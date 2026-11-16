"""The chapter's two charts, from the captured outputs of s01 and s03."""
import csv

from _common import OUT, table


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


raw = table("s01_ema", r"raw weights +: FID +([\d.]+)")[0]
emas = table("s01_ema", r"half-life +(\d+) steps : FID +([\d.]+)")
write("ema.csv", ("half_life", "fid", "raw"), [(h, f, raw) for h, f in emas])

stages = table("s03_stages", r"\n +([\d,]+) +([\d.]+) +([\d.]+)")
write("stages.csv", ("compute", "plain", "staged"),
      [(c.replace(",", ""), a, b) for c, a, b in stages])

print("written")
