"""Reviewing a design document with the seven questions (chapter 27)."""
import numpy as np

DOC = {  # a returns-prediction service, as its first draft states it
    "requests per second": 120,  # computed as orders a day / 86,400
    "orders a day": 10.4e6, "busiest hour's share of a day's orders": 0.11,
    "latency budget ms": 80, "shard fan-out": 32, "shard p50 ms": 6,
    "budget check": "32 shards at p50 6 ms, in parallel: 6 ms, well inside 80",
    "label": "item returned", "label arrives within days": 30,
    "training": "daily, on the last 7 days of orders",
}
gaps = []
mean = DOC["orders a day"] / 86_400
peak = DOC["orders a day"] * DOC["busiest hour's share of a day's orders"] / 3600
if DOC["requests per second"] < peak:
    gaps.append(f"estimates: {DOC['requests per second']} req/s is the day's mean, "
                f"{mean:.1f}; the busiest hour runs at {peak:.0f}")
rng = np.random.default_rng(0)
shard = 6 * rng.lognormal(0, 0.35, (100_000, 32))
shard += np.where(rng.random(shard.shape) < 0.01, rng.uniform(20, 60, shard.shape), 0)
p99 = np.quantile(shard.max(axis=1), 0.99)
if p99 > DOC["latency budget ms"] / 2:
    gaps.append(f"serving: the slowest of 32 shards has p99 {p99:.0f} ms, not 6: over "
                f"half the {DOC['latency budget ms']} ms budget for one stage")
if DOC["label arrives within days"] > 7:
    gaps.append("data and labels: returns arrive within 30 days; a model trained on "
                "the last 7 days sees most returns as kept")
for gap in gaps:
    print("gap:", gap)
print(f"{len(gaps)} gaps found by questions 2, 3 and 5")
