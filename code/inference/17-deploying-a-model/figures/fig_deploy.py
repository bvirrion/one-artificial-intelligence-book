"""Exact data for chapter 17's detection chart: how often s08's test catches a canary that passes 10 % fewer
answers, against the canary's duration, for three shares of a service of one request a second."""
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s08 = runpy.run_path(str(HERE / "steps" / "s08_small_sample.py"), run_name="figure")
    alarms, bad = s08["alarms"], s08["GOOD"] * (1 - s08["DROP"])
    rows = ["minutes,share1,share5,share25"]
    for minutes in (5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720):
        rows.append(f"{minutes}," + ",".join(f"{alarms(s, minutes, bad):.4f}" for s in (0.01, 0.05, 0.25)))
    (OUT / "detection.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
