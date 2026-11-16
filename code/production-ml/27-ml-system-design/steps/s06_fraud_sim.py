"""Worked design: a fraud check at checkout, simulated at its peak (chapter 27)."""
import numpy as np

rng = np.random.default_rng(0)
N = 200_000


def service(n):
    """ms for one request: network, feature fetch (1 in 100 is slow), the model."""
    fetch = 3 * rng.lognormal(0, 0.4, n) + np.where(rng.random(n) < 0.01, 30, 0)
    return 4 + fetch + 4 * rng.lognormal(0, 0.2, n)


def latencies(rate_per_s, workers):
    """Each request's ms from arrival to answer, first come first served."""
    arrive = np.cumsum(rng.exponential(1000 / rate_per_s, N))
    free = np.zeros(workers)
    out = np.empty(N)
    for i, (t, s) in enumerate(zip(arrive, service(N), strict=True)):
        w = free.argmin()
        start = max(t, free[w])
        free[w] = start + s
        out[i] = free[w] - t
    return out


print("rate req/s  workers   p50 ms   p99 ms   over 50 ms   busy")
for rate, workers in ((41.7, 1), (41.7, 2), (417, 4), (417, 8)):
    lat = latencies(rate, workers)
    busy = rate * service(N).mean() / 1000 / workers
    p50, p99 = np.quantile(lat, [0.5, 0.99])
    print(f"{rate:9.1f} {workers:8d} {p50:8.1f} {p99:8.1f} {np.mean(lat > 50):11.4f}"
          f" {busy:6.2f}")
