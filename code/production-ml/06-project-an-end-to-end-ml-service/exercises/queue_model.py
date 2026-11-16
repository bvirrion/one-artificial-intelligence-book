"""Exercise 8: from the measured service time, the rate at which the queue alone eats a 50 ms budget."""
import math
from pathlib import Path

import pandas as pd

FIG = Path(__file__).resolve().parents[4] / "figdata/production-ml/06-project-an-end-to-end-ml-service"
parts = pd.read_csv(FIG / "measured_parts.csv").set_index("part")
load = pd.read_csv(FIG / "measured_load.csv")
s = parts.loc["whole request (score)", "mean_ms"] / 1000  # seconds per request, one at a time
mu = 1 / s
print(f"mean service time {1000 * s:.2f} ms: at most {mu:.0f} requests/s on one core")
lam = mu - math.log(100) / 0.050  # M/M/1: the time in system is exponential with rate mu - lambda
print(f"M/M/1: p99 reaches 50 ms at {lam:.0f} requests/s (utilisation {lam / mu:.0%})")
for _, row in load.iterrows():
    rho = row.rate / mu
    model = 1000 * math.log(100) / (mu - row.rate) if row.rate < mu else math.inf
    print(f"{int(row.rate):3d} requests/s: utilisation {rho:4.0%}, M/M/1 p99 {model:6.1f} ms, "
          f"measured p99 {row.p99_ms:6.1f} ms")
