"""Chart data for chapter 27, read from the captured outputs: recall of each fact by
occurrence count (s03), confidence histograms of the known and of strangers (s05), the
reliability diagram (s06), and coverage against error (s07). Seconds."""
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
    rows = re.findall(rf"^\s*(\d+) +{F} +{F} +{F} +{F}$", text("s03_recall"), re.M)
    write("recall.csv", ["count", "town", "year", "job", "home"], rows)
    rows = re.findall(rf"^{F}-{F} +(\d+) +(\d+)$", text("s05_confidence"), re.M)
    write("confidence.csv", ["low", "high", "known", "strangers"], rows)
    rows = re.findall(rf"^{F} +(\d+) +{F} +{F} +[-+][\d.]+$", text("s06_reliability"), re.M)
    write("reliability.csv", ["low", "n", "confidence", "accuracy"], rows)
    rows = re.findall(rf"^ +{F} +{F} +{F} +(\d+) +(\d+)$", text("s07_abstain"), re.M)
    # labels above the curve, below it near the dashed line, none where points coincide
    above = {"0.10": "0--0.1", "0.30": "0.3", "0.40": "0.4", "0.50": "0.5", "0.60": "0.6",
             "0.70": "0.7", "0.80": "0.8"}
    below = {"0.90": "0.9", "0.95": "0.95"}
    rows = [[*r, above.get(r[0], below.get(r[0], "-")), int(r[0] in above),
             int(r[0] in below)] for r in rows]
    write("coverage.csv", ["threshold", "answered", "error", "strangers", "lost", "label",
                           "above", "below"], rows)


if __name__ == "__main__":
    main()
