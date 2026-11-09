"""Chart data for chapter 28, read from the captured outputs: recall against document length for each design, the
mean of two seeds (s09), with the retrieval design (s08) and the truncation baseline (s02); and recall against
laptop seconds a training step (s12)."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name
F = r"([\d.]+)"


def text(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = {}
    for m in re.finditer(rf"^(\w+) +\d +{F} +{F} +{F} +\d+$", text("s09_harness"), re.M):
        seeds.setdefault(m[1], []).append([float(m[i]) for i in (2, 3, 4)])
    mean = {d: [sum(col) / len(col) for col in zip(*rows, strict=True)] for d, rows in seeds.items()}
    retrieve = [float(m[2]) for m in re.finditer(rf"^ +\d+ +\d+ +{F} +{F}", text("s08_retrieve"), re.M)]
    cut = [float(m[1]) for m in re.finditer(rf"recall {F}, loss", text("s02_trunc_baseline"))]
    rows = [[L, *(f"{mean[d][i]:.3f}" for d in ("full", "window", "sparse", "ssm")),
             f"{retrieve[i]:.3f}", f"{cut[i]:.3f}"] for i, L in enumerate((256, 512, 1024))]
    write("lengths.csv", ["L", "full", "window", "sparse", "ssm", "retrieve", "truncate"], rows)
    names = {"full": ("full attention", "north east"), "window": ("window", "north"),
             "sparse": ("sparse", "south"), "ssm": ("state space", "north")}  # label, and where it sits
    rows = []
    for m in re.finditer(rf"^(\w+) +{F} {F} +{F} ", text("s12_report"), re.M):
        rows.append([m[1], m[4], f"{(float(m[2]) + float(m[3])) / 2:.3f}", *names[m[1]]])
    write("cost.csv", ["design", "seconds", "recall", "label", "anchor"], rows)


if __name__ == "__main__":
    main()
