"""Chart data for ch. 10 (s06): the student's agreement with the teacher on 600 held-out tasks against the number of
queries, for each API shape. copy.csv: n, text, top5, full."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import copycat  # noqa: E402

OUT = HERE.parents[2] / "figdata/safeguards/10-model-extraction-and-weight-security"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "copy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "text", "top5", "full"])
        for n in (100, 300, 1000, 3000):
            w.writerow([n] + [f"{copycat.copy(s, n)['agreement']:.3f}" for s in ("text", "top5", "full")])


if __name__ == "__main__":
    main()
