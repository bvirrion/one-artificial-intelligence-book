"""Exercise 7: the two readings of 6PD for a mixture of experts. For each, the tokens at which
the presumption binds, and the utilisation that the stated GPU-hours would then imply."""
from common import step

s = step("s04_estimate.py")
for r in s["load"]("gpai_estimation.csv"):
    if not r["active"]:
        continue
    P, A = float(r["params"]), float(r["active"])
    print(f"{r['model']}: {P / A:.1f}x more parameters in all than active")
    for label, p in (("all", P), ("active", A)):
        line = f"  {label:6} tokens at 10^25: {1e25 / (6 * p) / 1e12:7.2f}T"
        if r["tokens"]:
            implied = 6 * p * float(r["tokens"]) / (float(r["gpu_hours"]) * 3600 * 1979e12)
            line += f"; utilisation of the 8-bit peak implied: {implied:.2f}"
        print(line)
