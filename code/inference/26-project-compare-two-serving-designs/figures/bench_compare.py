"""Measured data for chapter 26's two measured charts, from the runs that s07, s08 and s09 saved in
.lab-cache/inference/26 when they were captured: goodput against the offered rate with B - A's paired interval,
and A against A beside B against A for each metric. Not run by tools/figdata.sh: it reads measured runs, and its
digits are those runs'. Run it after capturing the chapter's measured steps."""
import json
import os
import platform
import runpy
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
SAVE = HERE.parents[2] / ".lab-cache" / "inference" / "26"
LABELS = {"goodput": "goodput", "ttft50": "TTFT p50", "ttft99": "TTFT p99", "itl50": "ITL p50",
          "compute": "compute"}


def main():
    os.chdir(HERE)
    P = runpy.run_path("steps/s08_paired.py")
    N = P["N"]
    saved = {s: json.loads((SAVE / f"{s}.json").read_text()) for s in ("s07_a_vs_a", "s08_paired",
                                                                        "s09_load_sweep")}
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["offered,a,b,diff,lo,hi"]
    for rate, runs in saved["s09_load_sweep"].items():
        offered = len(P["D"]["T"]["make"](float(rate), 20.0)) / 20.0
        a, b = (sum(p[d]["goodput"] for p in runs) / len(runs) for d in "AB")
        mean, lo, hi = P["interval"]([p["B"]["goodput"] - p["A"]["goodput"] for p in runs])
        lines.append(f"{offered:.2f},{a:.3f},{b:.3f},{mean:.3f},{lo:.3f},{hi:.3f}")
    (OUT / "measured_sweep.csv").write_text("\n".join(lines) + "\n")
    diffs = [N["relative"](p) for p in saved["s07_a_vs_a"]]
    lines = ["y,metric,floor,mean,minus,plus"]
    for y, m in enumerate(N["METRICS"]):
        floor = 100 * max(abs(d[m]) for d in diffs)
        mean, lo, hi = P["interval"]([p["B"][m] / p["A"][m] - 1 for p in saved["s08_paired"]])
        lines.append(f"{y},{LABELS[m]},{floor:.2f},{100 * mean:.2f},{100 * (mean - lo):.2f},"
                     f"{100 * (hi - mean):.2f}")
    (OUT / "measured_noise.csv").write_text("\n".join(lines) + "\n")
    (OUT / "measured_compare.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; two engines of 8 slots, admission limit 0, "
        f"LATENCY, workers one thread each; from the captured runs of s07, s08 and s09; "
        f"{time.strftime('%Y-%m-%d')}\n")


if __name__ == "__main__":
    main()
