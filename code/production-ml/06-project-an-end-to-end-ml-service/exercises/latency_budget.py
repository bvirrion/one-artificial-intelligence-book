"""Weekend problem: from the measured costs (figures/bench_latency.py), the largest model that keeps p99 within
50 ms at the shop's peak rate on this laptop."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from lab.shopworld import make_world

FIG = Path(__file__).resolve().parents[4] / "figdata/production-ml/06-project-an-end-to-end-ml-service"
BUDGET = 50.0
parts = pd.read_csv(FIG / "measured_parts.csv").set_index("part")
model = pd.read_csv(FIG / "measured_model.csv")
load = pd.read_csv(FIG / "measured_load.csv")

print("Part I: one request at a time (ms)")
for name, row in parts.iterrows():
    print(f"  {name:28s} p50 {row.p50_ms:6.3f}  p99 {row.p99_ms:6.3f}  mean {row.mean_ms:6.3f}")
rest = parts.loc["whole request (score)", "mean_ms"] - parts.loc[
    ["features (reads and frame)", "model call", "HTTP round trip (health)"], "mean_ms"].sum()
print(f"  the mean request less its three parts: {rest:.3f} ms (JSON, schema check, thread)")

print("Part II: the model's cost per node visit")
for leaves, g in model.groupby("leaves"):
    one = np.polyfit(g.node_visits, g.p50_ms, 1)
    batch = np.polyfit(g.node_visits, g.batch_us_per_row, 1)
    depth = (g.node_visits / g.trees).mean()
    print(f"  {leaves:3d} leaves: mean depth {depth:4.1f}; one row {1e6 * one[0]:5.1f} ns per visit "
          f"+ {one[1]:.2f} ms; in a batch {1e3 * batch[0]:5.1f} ns per visit")
g = model[model.leaves == 31]
slope = np.polyfit(g.node_visits, g.p50_ms, 1)[0]
depth31 = float((g.node_visits / g.trees).mean())
now = g[g.trees == 300].iloc[0]
fixed = parts.loc["whole request (score)", "p99_ms"] - now.p99_ms
room = BUDGET - parts.loc["whole request (score)", "p99_ms"]
visits = now.node_visits + room / slope
print(f"  room under the budget at p99: {BUDGET:g} - {parts.loc['whole request (score)', 'p99_ms']:.3f} "
      f"= {room:.2f} ms")
print(f"  largest model: {visits:,.0f} node visits, about {visits / depth31:,.0f} trees of 31 leaves "
      f"(the measured range stops at {g.node_visits.max():,.0f}); fixed p99 {fixed:.2f} ms")

print("Part III: the peak")
o = make_world(seed=0).orders
hour, minute = (o.ts // 3600).value_counts().max(), (o.ts // 60).value_counts().max()
print(f"  busiest hour {hour} orders ({hour / 3600:.3f} per second); busiest minute {minute} orders")
mu = 1000 / parts.loc["whole request (score)", "mean_ms"]
lam = hour / 3600
print(f"  utilisation at the busiest hour: {lam / mu:.5f}; M/M/1 p99 "
      f"{1000 * math.log(100) / (mu - lam):.1f} ms against {1000 * math.log(100) / mu:.1f} ms when idle")
for _, row in load.iterrows():
    print(f"  measured: {int(row.rate):3d} requests/s, p99 {row.p99_ms:8.1f} ms"
          f"{'  (over budget)' if row.p99_ms > BUDGET else ''}")
