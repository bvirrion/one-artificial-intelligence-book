"""Exact data for chapter 11's charts: the tornado of both programmes against each assumed input,
in per cent of the base total; the Monte Carlo distribution of DeepSeek-V3's programme cost with
its P10, P50 and P90; and the cumulative cost of training then serving at three demand plateaus."""
import contextlib
import io
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "industry" / HERE.name
sys.path.insert(0, str(HERE))
import costmodel as cm  # noqa: E402

LABELS = {"gpu_hour_price": "GPU-hour price", "experiments": "experiments", "failures": "failed runs",
          "data": "data", "staff": "staff headcount", "loading": "staff cost loading"}


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng, record = cm.ranges(), cm.runs()
    order = list(LABELS)
    for key, run in (("ds", record["DeepSeek-V3"]), ("ll", record["Llama 3.1 405B"])):
        def total(x, hours=run.gpu_hours):
            return cm.programme_cost(x, hours)
        base = total({k: v[1] for k, v in rng.items()})
        rows = {name: (lo, hi) for name, lo, hi in cm.tornado(total, rng)}
        offset = 0.18 if key == "ds" else -0.18
        lines = ["y,label,minus,plus"]
        for i, name in enumerate(reversed(order)):
            lo, hi = rows[name]
            lines.append(f"{i + offset:.2f},{LABELS[name]},{100 * (base - lo) / base:.3f},"
                         f"{100 * (hi - base) / base:.3f}")
        write(f"tornado_{key}.csv", lines)
    write("tornado_ticks.csv", ["y,label"] + [f"{i},{LABELS[n]}" for i, n in enumerate(reversed(order))])

    hours = record["DeepSeek-V3"].gpu_hours
    draws = cm.monte_carlo(lambda x: cm.programme_cost(x, hours), rng) / 1e6
    counts, edges = np.histogram(draws, bins=np.arange(40, 242, 5))
    write("mc_hist.csv", ["left,count"] + [f"{e:.0f},{c}" for e, c in zip(edges, list(counts) + [0], strict=True)])
    p10, p50, p90 = np.percentile(draws, [10, 50, 90])
    write("mc_pct.csv", ["name,value", f"P10,{p10:.3f}", f"P50,{p50:.3f}", f"P90,{p90:.3f}"])

    s = step("s07_lifetime.py")
    lines = ["month,t10,t100,t1000"]
    curves = []
    for plateau in (10e9, 100e9, 1e12):
        days = cm.demand(plateau, days=730)
        monthly = [cm.serving_year(days[m * 30:(m + 1) * 30], s["cost"]) for m in range(24)]
        curves.append(np.cumsum([0.0] + monthly) + s["training"])
    for m in range(25):
        lines.append(f"{m}," + ",".join(f"{c[m] / 1e6:.3f}" for c in curves))
    write("lifetime.csv", lines)


if __name__ == "__main__":
    main()
