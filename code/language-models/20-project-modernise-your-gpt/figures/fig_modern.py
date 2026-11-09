"""Chart data for chapter 20, from the cached runs (no training here):
cumulative.csv, the greedy procedure in the chapter's order: after each try, the mean validation loss of seeds 1-3
of the model tried, with the seeds' smallest and largest, and of the model kept;
aa.csv, the A/A runs: the mean null gain of every three of the ten seeds, binned."""
import csv
import itertools
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name


def spread(vals):
    """Mean, lowest, highest, and the error bar's lengths above and below the mean."""
    m = statistics.mean(vals)
    return [round(v, 4) for v in (m, min(vals), max(vals), max(vals) - m, m - min(vals))]


def main() -> None:
    sys.path.insert(0, str(HERE / "exercises"))
    from decide import ORDER, greedy
    from harness import SEEDS, null_gains, run

    OUT.mkdir(parents=True, exist_ok=True)
    steps, _ = greedy(ORDER)
    with open(OUT / "cumulative.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "label", "tried", "lo", "hi", "up", "down", "kept_val", "kept"])
        kept = ()
        vals = [run(kept, s)["val"] for s in SEEDS]
        writer.writerow([0, "plain", *spread(vals), round(statistics.mean(vals), 4), 1])
        for x, (change, _, keep) in enumerate(steps, 1):
            vals = [run(kept + (change,), s)["val"] for s in SEEDS]
            if keep:
                kept = kept + (change,)
            now = statistics.mean(run(kept, s)["val"] for s in SEEDS)
            writer.writerow([x, change, *spread(vals), round(now, 4), int(keep)])
    d = null_gains()
    means = [statistics.mean(t) for t in itertools.combinations(d, 3)]
    width = 0.002
    lo = min(means) // width * width
    with open(OUT / "aa.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["centre", "count"])
        for i in range(int((max(means) - lo) / width) + 1):
            left = lo + i * width
            writer.writerow([round(left + width / 2, 4), sum(left <= m < left + width for m in means)])


if __name__ == "__main__":
    main()
