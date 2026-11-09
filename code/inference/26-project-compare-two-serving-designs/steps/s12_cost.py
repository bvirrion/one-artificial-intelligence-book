"""Cost per million good tokens, each design: on the laptop from s08's runs and chapter 24's
assumed prices; for sixteen rented A100s, from s11's simulation and a dated price."""
import csv
import json
import runpy

import numpy as np
from lab.servesim import fleet

P, F = runpy.run_path("steps/s08_paired.py"), runpy.run_path("steps/s11_sim_scale.py")
D, Q = P["D"], P["Q"]
LAPTOP, YEARS, WATTS, KWH, SHARE = 1500.0, 3, 30.0, 0.25, 2 / 16  # assumed; 2 cores of 16
ROWS = csv.DictReader(open("../../../data/inference/gpus_2026-11.csv", encoding="utf8"))
A100 = float(next(r for r in ROWS if r["name"] == "A100 80GB SXM")["price_gpu_hour"])
hourly = (LAPTOP / (YEARS * 365 * 24) + WATTS / 1000 * KWH) * SHARE


def per_million(dollars_an_hour, good_tokens, seconds):
    return dollars_an_hour / (3600 * good_tokens / seconds) * 1e6


pairs = json.loads((D["SAVE"] / "s08_paired.json").read_text())
print(f"laptop, two cores at ${hourly:.4f} an hour (assumed), mean of {len(pairs)} pairs:")
for d in "AB":
    good = np.mean([p[d]["good_tokens"] for p in pairs])
    busy = np.mean([p[d]["compute"] / p[d]["tokens"] for p in pairs])  # core-seconds a token
    print(f"  {d}: ${per_million(hourly, good, D['T']['SECONDS']):.4f} a million good tokens "
          f"at this load; ${hourly / 2 * busy / 3600 * 1e6:.4f} with the cores always busy")
trace = F["D"]["T"]["make"](F["PER_WORKER"] * 16, F["SECONDS"])
print(f"16 A100s at ${A100} an hour each (listed 2026-11), simulated:")
for kind in ("A", "B", "B, bounded"):
    records = fleet(trace, F["Design"](kind), F["GPU"], 16, F["SLOTS"],
                    cache_blocks=F["CACHE"])
    good = sum(len(r.times) for r in records if Q["good"](r))
    print(f"  {kind:10}: ${per_million(16 * A100, good, F['SECONDS']):.2f} a million good "
          f"tokens; {good / sum(len(r.times) for r in records):.0%} of the tokens are good")
