"""Write the chart data of the five changes: the validation loss of each run of s10, read from its captured output
(each run is a real training run; s10 itself takes about a minute)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
LABELS = {"three weeks ago:": "none (three weeks ago)", "typo+team+data+threads+kernels": "all five"}


def five():
    rows = []
    for line in (HERE / "outputs" / "s10_five.txt").read_text().splitlines()[1:]:
        label, val = re.match(r"(.+?)\s+val (\S+)", line).groups()
        rows.append((LABELS.get(label, label.replace("+", " + ")), float(val)))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "five.csv", "w") as f:
        f.write("label,val\n")
        for label, val in five():
            f.write(f"{label},{val:.6f}\n")
    print("wrote", OUT / "five.csv")
