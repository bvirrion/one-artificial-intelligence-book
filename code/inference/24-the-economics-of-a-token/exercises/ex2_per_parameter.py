"""Exercise 24.2: the laptop's BASE against the H100's 6.7B, in dollars a million tokens and
in dollars a million tokens for each billion parameters, both at 100 % utilisation."""
from common import step

laptop = step("s02_laptop.py")
hourly = laptop["amortised_hourly"](1500.0, 3) + 30 / 1000 * 0.25
base = laptop["cost_per_million"](hourly, 1700)
s = step("s04_hardware.py")
h100 = s["gpus"]()["H100 SXM"]
big = s["cost_per_million"](h100, s["largest_batch"](h100, 1000, 0.05), 1000)[0]
for name, cost, params in (("laptop, BASE", base, 942_848), ("H100, 6.7B", big, 6.7e9)):
    print(f"{name:12}: ${cost:.4f} a million tokens, ${cost / params * 1e9:9.4f} a billion parameters")
