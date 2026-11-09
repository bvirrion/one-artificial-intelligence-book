"""Chart data for chapter 21: what grows with T (from s01's captured output), recall against distance back for each
design (the cached runs), the sparse pattern at a small size, and recall against the laptop's time a step (from
s10's captured output). Seconds, once the runs are cached."""
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name


def rows(step):
    """The lines of a captured output that start with a number or a design, split on spaces."""
    text = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]
    return [line.split() for line in text if re.match(r"\s+(\d|full|window|sparse|compressed)", line)]


def main() -> None:
    sys.path.insert(0, str(HERE / "exercises"))
    from harness import long
    from longctx import DESIGNS, allowed

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "grow.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["T", "ms", "attention", "other"])
        for T, ms, att, other in rows("s01_grow"):
            w.writerow([T, ms, att, other])
    records = {d: long(d) for d in DESIGNS}
    with open(OUT / "recall.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["back", *DESIGNS])
        for a in range(0, 512, 32):
            row = [a + 16]
            for d in DESIGNS:
                hit = [h for h, k in zip(records[d]["hits"], records[d]["back"], strict=True) if a <= k < a + 32]
                row.append(f"{sum(hit) / len(hit):.3f}")
            w.writerow(row)
    ok = allowed("sparse", 40, w=8, c=2)
    window = allowed("window", 40, w=8)
    with open(OUT / "mask.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "query", "kind"])
        for i in range(40):
            for j in range(40):
                if ok[i, j]:
                    w.writerow([j, i, 0 if window[i, j] else 1])
    with open(OUT / "budget.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design", "ms", "near", "far", "anchor"])
        place = {"full": "east", "window": "north", "sparse": "south", "compressed": "north west"}
        for design, ms, near, far, _ in rows("s10_table"):
            w.writerow([design, ms, near, far, place[design]])


if __name__ == "__main__":
    main()
