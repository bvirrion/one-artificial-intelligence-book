"""The guidelines' two ways to estimate training compute, applied to stated configurations:
hardware-based, C = N L H U, with the guidelines' 50 % utilisation; architecture-based, 6 P D,
with all parameters as their formula says, and with the active ones of a mixture of experts.
The 8-bit peak is used unless the run is stated to be 16-bit."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PRESUMPTION = 1e25
U = 0.5                                     # the utilisation the guidelines' examples assume


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


peaks = {(p["gpu"], p["precision"]): float(p["peak_tflops"]) * 1e12
         for p in load("gpai_peaks.csv")}
for precision in ("16-bit", "8-bit"):             # no H800 sheet: the H100's peaks
    peaks["H800", precision] = peaks["H100", precision]


def estimates(r):
    out, hours = {}, float(r["gpu_hours"]) * 3600
    for (gpu, precision), h in peaks.items():
        if gpu == r["gpu"] and not (precision == "8-bit" and r["precision_stated"] == "BF16"):
            out[f"hardware, {precision} peak"] = hours * h * U
    if r["tokens"]:
        out["6PD, all parameters"] = 6 * float(r["params"]) * float(r["tokens"])
        if r["active"]:
            out["6PD, active parameters"] = 6 * float(r["active"]) * float(r["tokens"])
    return out


for r in load("gpai_estimation.csv"):
    est = estimates(r)
    lo, hi = min(est.values()), max(est.values())
    print(f"{r['model']} ({r['gpu']}, {float(r['gpu_hours']) / 1e6:.2f}M GPU-hours):")
    for name, c in sorted(est.items(), key=lambda kv: kv[1]):
        side = "above" if c > PRESUMPTION else "below"
        factor = max(c, PRESUMPTION) / min(c, PRESUMPTION)
        print(f"  {name:24} {c:9.2e}  {side} 10^25 by {factor:5.2f}x")
    print(f"  band: {hi / lo:.1f}x between methods")
