"""Write the accuracy-against-length chart's data from the captured outputs of s01 and s03."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def accuracies(step):
    text = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")
    return {int(m[1]): m[2] for m in re.finditer(r"length +(\d+): sequences ([\d.]+)", text)}


def main():
    plain, attention = accuracies("s01_bottleneck"), accuracies("s03_attention")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "lengths.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["length", "plain", "attention"])
        for length in sorted(plain):
            out.writerow([length, plain[length], attention[length]])


if __name__ == "__main__":
    main()
