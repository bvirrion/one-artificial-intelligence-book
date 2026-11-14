"""Exact data for chapter 7's charts: filed capital expenditure by firm and year; the yearly
depreciation of one cluster under three lives; owning and renting per useful GPU-hour."""
import contextlib
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "industry" / HERE.name


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = step("s01_capex.py")
    lines = ["year," + ",".join(s["FIRMS"])]
    for y in s["YEARS"]:
        lines.append(y + "," + ",".join(f"{s['cell'][f, y]['capex']:.3f}" for f in s["FIRMS"]))
    (OUT / "capex.csv").write_text("\n".join(lines) + "\n")
    s = step("s04_depreciation.py")
    lines = ["year,life4,life5,life6"]
    charges = {life: s["straight_line"](s["PRICE"], life, 6) for life in (4, 5, 6)}
    for y in range(6):  # a step plot: each year's charge from its start to its end
        for edge in (y, y + 1):
            lines.append(f"{edge}," + ",".join(f"{charges[life][y] / 1e6:.1f}" for life in (4, 5, 6)))
    (OUT / "lives.csv").write_text("\n".join(lines) + "\n")
    s = step("s08_breakeven.py")
    lines = ["u,own5,own6,ondemand,cluster"]
    for k in range(15, 101):
        u = k / 100
        lines.append(f"{u:.2f},{s['own'][5] / u:.4f},{s['own'][6] / u:.4f},"
                     f"{s['RENT']['on demand']:.2f},{s['RENT']['256-GPU cluster']:.2f}")
    (OUT / "tco.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
