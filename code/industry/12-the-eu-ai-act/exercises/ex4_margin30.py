"""Exercise 4: the guidelines accept an estimate within 30 % of the truth. Which estimates of
stage 4 leave the presumption inside that band, and what utilisation puts each hardware-based
estimate exactly at 10^25?"""
from common import step

s = step("s04_estimate.py")
for r in s["load"]("gpai_estimation.csv"):
    for name, c in s["estimates"](r).items():
        inside = 0.7 * c <= s["PRESUMPTION"] <= 1.3 * c
        line = f"{r['model']:15} {name:24} {c:9.2e}  10^25 within 30%: {'yes' if inside else 'no '}"
        if name.startswith("hardware"):
            line += f"  U at 10^25: {s['U'] * s['PRESUMPTION'] / c:.3f}"
        print(line)
