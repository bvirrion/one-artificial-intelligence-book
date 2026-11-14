"""Exact data for chapter 8's charts: the index of each stage on one basis in its latest period;
data-centre electricity as the two agencies estimate and project it."""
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
    s = step("s02_hhi.py")
    lines = ["pos,label,low,high,extra"]
    picks = [("lithography (EUV)", "sole supplier as stated", "2026-11", "EUV lithography"),
             ("foundry", "pure-foundry share", "2026Q2", "pure foundry Q2 2026"),
             ("HBM", "revenue", "2026Q2", "HBM revenue Q2 2026"),
             ("HBM", "revenue", "2025Q2", "HBM revenue Q2 2025")]
    for pos, (stage, basis, period, label) in enumerate(reversed(picks)):
        g = s["groups"][stage, basis, period]
        named = [r["share"] for r in g if r["firm"] != "Others"]
        others = sum(r["share"] for r in g if r["firm"] == "Others")
        low, high = s["hhi"](named, others)
        lines.append(f"{pos},{label},{low:.0f},{high:.0f},{high - low:.0f}")
    (OUT / "hhi.csv").write_text("\n".join(lines) + "\n")
    s = step("s04_power.py")
    world = ["year,twh,minus,plus"]
    us = ["year,twh,minus,plus"]
    for (source, year), values in sorted(s["twh"].items(), key=lambda kv: kv[0][1]):
        mid = values[0] if len(values) != 2 else sum(values) / 2
        lo, hi = (values[-2], values[-1]) if len(values) > 1 else (mid, mid)
        row = f"{year},{mid:.1f},{mid - lo:.1f},{hi - mid:.1f}"
        (world if source == "IEA" else us).append(row)
    (OUT / "world.csv").write_text("\n".join(world) + "\n")
    (OUT / "us.csv").write_text("\n".join(us) + "\n")


if __name__ == "__main__":
    main()
