"""Chart data: the sinusoid table as a heatmap, and the loss by position past the block from the captured output."""
import csv
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def sinusoid(p, c, d):
    """Channel c of position p, as in Vaswani et al. section 3.5."""
    angle = p / 10000 ** ((c - c % 2) / d)
    return math.sin(angle) if c % 2 == 0 else math.cos(angle)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    T, d = 64, 32
    write("sinusoids.csv", ["p", "c", "v"], [(p, c, f"{sinusoid(p, c, d):.4f}") for c in range(d) for p in range(T)])
    text = (HERE / "outputs" / "s12_extend.txt").read_text(encoding="utf8")
    rows = {m[0]: m[1].split() for m in re.findall(r"^(\S.*?)\s{2,}(\d[\d. ]+)$", text, re.M)}
    names = ["none", "learned", "sinusoid", "rope", "rope, v"]
    header = ["x", "none", "learned", "sinusoid", "rope", "ropev"]
    write("extend.csv", header, [(8 * b + 3.5, *(rows[n][b] for n in names)) for b in range(8)])


if __name__ == "__main__":
    main()
