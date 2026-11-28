"""Exercise 26.3: Patterson et al.'s runs priced at each chip's rated power (TDP) instead of the
measured average system power their Table 4 uses. Published inputs; arithmetic."""
import common  # noqa: F401
from published import TABLE4

TDP = {"Evolved Transformer NAS": 280, "T5": 450, "Meena": 450, "GShard-600B": 450,
       "Switch Transformer": 450, "GPT-3": 300}  # F6: TPU v2 280 W, TPU v3 450 W, V100 300 W
print("at TDP:")
for name, (chips, days, watts, pue, _) in TABLE4.items():
    mwh = days * 24 * chips * TDP[name] * pue / 1e6
    print(f"{name:24} {mwh:8.1f} MWh, {TDP[name] / watts:4.2f}x the measured {watts} W")
