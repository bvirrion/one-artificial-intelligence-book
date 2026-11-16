"""Chart data for chapter 20: night by night, the share of slots given to the tenth of
items with the most slots that night, and the true value of the slates as a share of
the best, for the greedy, epsilon and Thompson loops (the cached runs of s05-s06); and
the IPS and SNIPS estimates of the 32-factor model's click rate on 20 logged days,
against the truth (s11)."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from loopshop import N_ITEMS, loop  # noqa: E402


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def top_share(slates):
    c = np.sort(np.bincount(slates.ravel(), minlength=N_ITEMS))[::-1]
    return c[:N_ITEMS // 10].sum() / c.sum()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {"greedy": loop(), "epsilon": loop(eps=0.05), "thompson": loop(sigma=1.0)}
    rows_c, rows_v = [], []
    for night in range(60):
        rows_c.append([night] + [f"{top_share(r['slates'][night]):.4f}"
                                 for r in runs.values()])
        rows_v.append([night] + [f"{r['value'][night].mean() / r['best'][night].mean():.4f}"
                                 for r in runs.values()])
    write("concentration.csv", ["night", *runs], rows_c)
    write("value.csv", ["night", *runs], rows_v)
    text = (HERE / "outputs" / "s11_snips.txt").read_text(encoding="utf8")
    seeds = [line.split() for line in text.splitlines() if line.startswith("seed ")]
    write("estimates.csv", ["seed", "ips", "snips", "truth"],
          [[s[1], s[2], s[3], s[4]] for s in seeds])


if __name__ == "__main__":
    main()
