"""Exact data for chapter 9's charts: three firms' data revenue lines by year, as filed or stated;
the accuracy and cost of a majority label as raters are added, on invented inputs."""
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
    s = step("s01_deals.py")
    rows = s["load"]("data_revenue.csv")
    for firm in dict.fromkeys(r["firm"] for r in rows):
        lines = ["year,value"] + [f"{r['year']},{float(r['value_musd']):.3f}" for r in rows if r["firm"] == firm]
        (OUT / f"revenue_{firm.lower()}.csv").write_text("\n".join(lines) + "\n")
    s = step("s05_quality.py")
    lines = ["k,right75,right80,cost"]
    for k in range(1, 12, 2):
        cost = s["cost"](s["ITEMS"], k, 40.0)[1] / s["ITEMS"]
        lines.append(f"{k},{s['majority_right'](k, 0.75):.4f},{s['majority_right'](k, 0.80):.4f},{cost:.4f}")
    (OUT / "quality.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
