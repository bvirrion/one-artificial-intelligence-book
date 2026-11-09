"""Measured data for chapter 18's overload chart: the engine of chapter 16 at rising offered loads for 10 s each, with
no admission limit and with chapter 16's limit, and the requests a second whose first token came within 0.5 s. Not
run by tools/figdata.sh: its digits depend on the machine and on its load. About four minutes."""
import os
import runpy
from pathlib import Path

from lab.engine_ctl import Engine

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(HERE)
    s02 = runpy.run_path("steps/s02_overload.py", run_name="figure")
    rows = ["offered,good_nolimit,good_limit,refused_limit"]
    for rate in (5, 10, 15, 20, 25, 30, 40, 50, 60):
        cells = []
        for limit in (100_000, 0):
            with Engine(port=s02["PORT"], limit=limit) as engine:
                got = engine.replay(s02["trace"](rate), timeout=s02["SECONDS"] + 60)
            good = sum(not r.refused and r.first - r.arrival <= s02["TARGET"] for r in got)
            cells.append((len(got) / s02["SECONDS"], good / s02["SECONDS"], sum(bool(r.refused) for r in got)))
        rows.append(f"{cells[0][0]:.1f},{cells[0][1]:.1f},{cells[1][1]:.1f},{cells[1][2] / s02['SECONDS']:.1f}")
    (OUT / "measured_goodput.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
