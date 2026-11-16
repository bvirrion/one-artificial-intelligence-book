"""Exercise 7: the fraud service of s06 with one worker, at rising request rates: its
p50 and p99 against utilisation."""
import numpy as np

rng = np.random.default_rng(0)
N = 200_000


def service(n):
    fetch = 3 * rng.lognormal(0, 0.4, n) + np.where(rng.random(n) < 0.01, 30, 0)
    return 4 + fetch + 4 * rng.lognormal(0, 0.2, n)


print(" rate   busy   p50 ms   p99 ms")
for rate in (10, 20, 30, 40, 50, 60, 70, 80):
    s = service(N)
    gaps = rng.exponential(1000 / rate, N)
    wait = np.zeros(N)
    for i in range(1, N):  # Lindley: wait = previous wait + service - gap, if positive
        wait[i] = max(0.0, wait[i - 1] + s[i - 1] - gaps[i])
    lat = wait + s
    p50, p99 = np.quantile(lat, [0.5, 0.99])
    print(f"{rate:5d}  {rate * s.mean() / 1000:5.2f} {p50:8.1f} {p99:8.1f}")
