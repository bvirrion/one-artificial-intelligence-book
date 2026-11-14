"""Weekend problem: the two-second budget. A help search of 1.2 s of work split over k shards
searched in parallel: each shard takes 0.05 s plus its share, times a lognormal of spread 0.4,
and one shard call in a hundred waits out a 2-second timeout first (ASSUMED). The search is
done when its slowest shard returns."""
import math
import random


def search(rng, k):
    return max((0.05 + 1.2 / k) * math.exp(0.4 * rng.gauss(0, 1))
               + (2.0 if rng.random() < 0.01 else 0.0) for _ in range(k))


def q(xs, p):
    return sorted(xs)[int(p * len(xs))]


print("(1) one shard: median 1.25 s; p95 of a lognormal at 0.4: 1.25 x e^(0.4 x 1.645) ="
      f" {1.25 * math.exp(0.4 * 1.645):.3f} s")
print(" shards    p50     p95     p99   P(a timeout) = 1 - 0.99^k")
best = None
for k in range(1, 17):
    rng = random.Random(10)
    xs = [search(rng, k) for _ in range(20_000)]
    p95 = q(xs, .95)
    best = (p95, k) if best is None or p95 < best[0] else best
    print(f"{k:6} {q(xs, .5):7.3f} {p95:7.3f} {q(xs, .99):7.3f} {1 - 0.99 ** k:10.3f}")
print(f"lowest p95: {best[0]:.3f} s at {best[1]} shards")
k = math.ceil(math.log(0.95) / math.log(0.99))
print(f"1 - 0.99^k passes 0.05, the share of searches above the p95, from k = {k}")
