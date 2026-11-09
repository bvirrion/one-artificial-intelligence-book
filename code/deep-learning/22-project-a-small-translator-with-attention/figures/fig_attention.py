"""Write the two heat maps of s05 from its captured output: one row per (target word, source word)."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def blocks(text):
    """The two printed matrices, as lists of rows of integers (hundredths)."""
    found, rows = [], None
    for line in text.splitlines()[1:]:
        cells = line.split()
        if line.startswith(("GRU", "transformer")):
            rows = []
            found.append(rows)
        elif cells and cells[0] != "<s>":
            rows.append([int(v) for v in cells[1:]])
    return found


def main():
    text = (HERE / "outputs" / "s05_attention.txt").read_text(encoding="utf8")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("gru", "transformer"), blocks(text), strict=True):
        assert len(rows) == 11 and all(len(r) == 14 for r in rows), name
        with (OUT / f"attention_{name}.csv").open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["x", "y", "v"])
            for y, row in enumerate(rows):
                for x, v in enumerate(row):
                    out.writerow([x, y, v / 100])


if __name__ == "__main__":
    main()
