"""Exercise 4: hedged requests. With 32 shards, a shard call not answered after `wait`
ms is sent again to a second replica, and the faster answer wins."""
import numpy as np

rng = np.random.default_rng(0)
N, K = 100_000, 32


def shard(shape):
    base = 6 * rng.lognormal(0, 0.35, shape)
    return base + np.where(rng.random(shape) < 0.01, rng.uniform(20, 60, shape), 0)


first = shard((N, K))
print(f"no hedging: p50 {np.quantile(first.max(1), 0.5):.1f} ms, "
      f"p99 {np.quantile(first.max(1), 0.99):.1f} ms")
for wait in (8, 10, 15, 20):
    second = wait + shard((N, K))
    done = np.where(first > wait, np.minimum(first, second), first)
    slowest = done.max(axis=1)
    extra = np.mean(first > wait)
    print(f"hedge after {wait:2d} ms: p50 {np.quantile(slowest, 0.5):.1f} ms, p99 "
          f"{np.quantile(slowest, 0.99):.1f} ms, extra shard calls {extra:.3f}")
