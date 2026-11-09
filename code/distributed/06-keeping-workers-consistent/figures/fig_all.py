"""Write the chart data from the captured outputs: validation loss per rank, clean, with a seed per rank, and with
the schedule on rank 0 only."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name


def losses(step):
    text = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")
    return [float(v) for v in re.findall(r"validation loss (\d\.\d+)", text)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["rank,clean,seeds,rank0"]
    for r, values in enumerate(zip(losses("s01_table_run"), losses("s02_seeds"), losses("s03_sched"), strict=True)):
        rows.append(",".join([str(r), *(f"{v:.4f}" for v in values)]))
    (OUT / "validation.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
