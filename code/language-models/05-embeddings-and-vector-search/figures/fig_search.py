"""Chart data from the chapter's captured outputs: exact search time, and recall against queries per second."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = (HERE / "outputs" / "s03_exact.txt").read_text(encoding="utf8")
    write("exact.csv", ["n", "ms"], re.findall(r"^\s+(\d+)\s+([\d.]+)\s+\d+$", text, re.M))
    text = (HERE / "outputs" / "s12_curve.txt").read_text(encoding="utf8")
    for method in ("lsh", "ivf", "hnsw", "exact"):
        rows = re.findall(rf"^{method}\s+.*?(\d+)\s+([\d.]+)$", text, re.M)
        write(f"curve_{method}.csv", ["qps", "recall"], rows)


if __name__ == "__main__":
    main()
