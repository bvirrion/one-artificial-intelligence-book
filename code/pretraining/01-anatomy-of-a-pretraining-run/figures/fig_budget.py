"""Chart data from the captured outputs: the stage budget of one laptop run, and the two runs with and without the bug.

It reads outputs/s11_save.txt and outputs/s13_bug.txt, so it reruns nothing and its CSVs change only when those do.
"""
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name
STAGES = ["fetch", "extract", "filter", "dedup", "tokenise", "shard", "train", "evaluate", "save"]
SECONDS = [0.15, 0.15, 0.25, 0.01, 1.02, 0.14, 44.30, 6.81, 0.00]  # as in s15_cost.py


def budget(text):
    rows = {}
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] in STAGES and len(parts) == 5:
            rows[parts[0]] = (float(parts[1]), float(parts[3]), float(parts[4]))
    return rows


def losses(text):
    sites = float(re.search(r"held-out sites\s+model (\d\.\d+)", text).group(1))
    chapters = float(re.search(r"held-out chapters\s+model (\d\.\d+)", text).group(1))
    return sites, chapters


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clean = (HERE / "outputs" / "s11_save.txt").read_text(encoding="utf8")
    bug = (HERE / "outputs" / "s13_bug.txt").read_text(encoding="utf8")
    rows = budget(clean)
    total = sum(r[0] for r in rows.values())
    with open(OUT / "budget.csv", "w", encoding="utf8") as f:
        f.write("i,stage,seconds,share,mb_in,mb_out\n")
        for i, name in enumerate(STAGES):
            s, mb_in, mb_out = rows[name]
            f.write(f"{i},{name},{s:.2f},{100 * s / total:.2f},{mb_in:.2f},{mb_out:.2f}\n")
    with open(OUT / "bug.csv", "w", encoding="utf8") as f:
        f.write("x,clean,bug\n")
        for x, a, b in zip((0, 1), losses(clean), losses(bug), strict=True):
            f.write(f"{x},{a:.3f},{b:.3f}\n")
    with open(OUT / "cost.csv", "w", encoding="utf8") as f:  # a bug made at stage i and found at stage j >= i
        f.write("made,found,seconds,log10\n")
        for i in range(len(STAGES)):
            for j in range(i, len(STAGES)):
                cost = sum(SECONDS[i : j + 1])
                f.write(f"{i},{j},{cost:.2f},{math.log10(max(cost, 0.01)):.3f}\n")


if __name__ == "__main__":
    main()
