"""A latency budget, and what fan-out does to its tail (chapter 27)."""
import numpy as np

rng = np.random.default_rng(0)
BUDGET = {"network in": 5, "features": 15, "candidates": 30, "ranker": 40,
          "filters": 5, "network out": 5}  # ms of a 100 ms page budget
print("budget, ms:", ", ".join(f"{k} {v}" for k, v in BUDGET.items()),
      f"= {sum(BUDGET.values())}")


def shard(n):
    """One shard's latency, ms: lognormal around 6 ms, and one call in 100 stalls."""
    base = 6 * rng.lognormal(0, 0.35, n)
    return base + np.where(rng.random(n) < 0.01, rng.uniform(20, 60, n), 0)


print("candidates fanned out to k shards; the stage waits for the slowest")
print("   k   p50 ms   p99 ms   share of requests over the 30 ms stage budget")
for k in (1, 2, 4, 8, 16, 32, 64):
    slowest = shard(100_000 * k).reshape(100_000, k).max(axis=1)
    p50, p99 = np.quantile(slowest, [0.5, 0.99])
    over = np.mean(slowest > BUDGET["candidates"])
    print(f"{k:4d} {p50:8.1f} {p99:8.1f}   {over:.3f}")
print(f"one shard over 30 ms: {np.mean(shard(1_000_000) > 30):.4f}; "
      f"all 64 under it: {(1 - np.mean(shard(1_000_000) > 30)) ** 64:.3f}")
