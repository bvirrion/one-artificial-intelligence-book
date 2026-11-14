"""Exercise 5: a year of serving at a plateau of a trillion tokens a day, as the ramp after launch
is reached sooner or later, at the record's $2 and stage 4's throughput."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

cost = cm.cost_per_million(2.0, 2_000)
flat = 1e12 * 365 / 1e6 * cost
for ramp in (0, 30, 60, 120, 240):
    year = cm.serving_year(cm.demand(1e12, ramp=ramp), cost)
    print(f"ramp centred on day {ramp:3}: ${year / 1e6:6.2f}M, {year / flat:.1%} of a full year at the plateau")
