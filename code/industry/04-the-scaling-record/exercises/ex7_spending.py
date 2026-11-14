"""Exercise 7: if compute doubles every 5.7 months and FLOP per dollar every 52, how fast must
spending on the largest runs grow? Compared with Epoch's cost estimates (exercise 8)."""
import numpy as np
from common import step

c = step("s05_trend.py")
h = step("s08_hardware.py")
compute = c["doubling_months"](c["rows"])
hw = 12 / np.polyfit(h["t"], np.log2(h["per_dollar"]), 1)[0]
spend = 1 / (1 / compute - 1 / hw)
print(f"compute doubles every {compute:.1f} months, FLOP per dollar every {hw:.0f}: "
      f"spending every {spend:.1f} months")
print(f"per year: compute x{2 ** (12 / compute):.1f}, FLOP per dollar x{2 ** (12 / hw):.2f}, "
      f"spending x{2 ** (12 / spend):.1f}")
