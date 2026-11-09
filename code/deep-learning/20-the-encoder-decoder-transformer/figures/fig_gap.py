"""Write the free-running chart's data from the captured output of s10: one row per evaluation."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
LINE = re.compile(r"step +(\d+): tokens, teacher-forced ([\d.]+); free: tokens ([\d.]+),"
                  r" sentences ([\d.]+); p\^T ([\d.]+)")


def main():
    text = (HERE / "outputs" / "s10_free_running.txt").read_text(encoding="utf8")
    rows = LINE.findall(text)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "gap.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["step", "forced", "free", "sentences", "independent"])
        out.writerows(rows)


if __name__ == "__main__":
    main()
