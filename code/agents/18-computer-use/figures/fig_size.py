"""Click accuracy against the height of a row, at three screenshot scales (from s05)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s05_size import SIZES, table  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name

if __name__ == "__main__":
    rows = table()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "size.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_px", "half", "quarter", "eighth"])
        for i, size in enumerate(SIZES):
            w.writerow([round(18 * size)] + [f"{hits[i]:.3f}" for hits in rows.values()])
