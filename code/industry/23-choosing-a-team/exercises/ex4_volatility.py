"""Exercise 4: offer B's four-year value as the volatility of the share price changes, with the
price model of s04 (no expected gain, seed 23): the mean stays, the median and P10 fall."""
import numpy as np
from common import step

s = step("s04_price_paths.py")
b = s["offers"]["B private"]
for vol in (0.30, 0.60, 0.90):
    p = s["price_paths"](vol, np.random.default_rng(s["SEED"]))
    v = 4 * int(b["salary"]) + int(b["grant"]) * p[:, -1]
    q10, q50 = np.percentile(v, [10, 50]) / 1000
    print(f"volatility {vol:.0%}: mean {v.mean() / 1000:5.0f}k  P50 {q50:5.0f}k  P10 {q10:5.0f}k")
