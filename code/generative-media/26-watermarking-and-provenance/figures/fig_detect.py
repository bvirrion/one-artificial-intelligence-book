"""Chart data: the detector's z-score against the number of tokens read, for the plain and the
marked texts: the mean and the lowest marked, the highest plain (s02)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from mark import green_table, texts, z_score  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
table = green_table()
plain, marked = texts("plain")[0], texts("marked")[0]
with open(OUT / "detect.csv", "w", encoding="utf8") as f:
    f.write("tokens,plain_mean,plain_max,marked_mean,marked_min\n")
    for n in (25, 50, 100, 150, 200, 300, 400):
        zp, zm = z_score(plain[:, :n], table), z_score(marked[:, :n], table)
        f.write(f"{n},{zp.mean():.2f},{zp.max():.2f},{zm.mean():.2f},{zm.min():.2f}\n")
