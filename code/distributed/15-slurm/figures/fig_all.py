"""Write the chart data: arrival, wait and run time of each job of the simulated queue (captured s08)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = (HERE / "outputs" / "s08_queue.txt").read_text(encoding="utf8")
    rows = ["row,job,arrival,wait,run"]
    found = re.findall(r"^\s+(\w)\s+(\d+)\s+(\d+)s\s+(\d+)s\s+(\d+)s\s+(\d+)s$", text, re.M)
    for row, (job, _, arrival, start, end, wait) in enumerate(found):
        rows.append(f"{len(found) - row},{job},{arrival},{wait},{int(end) - int(start)}")
    (OUT / "queue.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
