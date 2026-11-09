"""Chart data: copy accuracy against the distance copied from, for windows of 4 and 8 and full attention, two blocks.
45 tiny trainings, about six minutes."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name


def main() -> None:
    sys.path.insert(0, str(HERE / "exercises"))
    from copy_task import accuracy

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "copy.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["back", "window4", "window8", "full"])
        for k in range(2, 17):
            writer.writerow([k - 1] + [f"{accuracy(window, k):.3f}" for window in (4, 8, None)])


if __name__ == "__main__":
    main()
