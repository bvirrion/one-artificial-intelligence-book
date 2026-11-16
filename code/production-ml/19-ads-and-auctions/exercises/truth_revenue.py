"""The weekend problem's check: n bidders with values uniform on [0, 1]; revenue of
second price (truthful), first price (bids (n - 1)/n of the value), and second price
with reserves from 0 to 0.9."""
import numpy as np

rng = np.random.default_rng(1961)
N = 400_000
RESERVES = np.round(np.arange(0.0, 0.91, 0.05), 2)
print("n   second   first    formula   best reserve   revenue with it   gain   1/((n+1)2^n)")
for n in (1, 2, 3, 5):
    v = np.sort(rng.random((N, n)), axis=1)
    second = v[:, -2] if n > 1 else np.zeros(N)
    first = (n - 1) / n * v[:, -1]
    with_r = [np.where(v[:, -1] >= r, np.maximum(second, r), 0.0).mean() for r in RESERVES]
    k = int(np.argmax(with_r))
    print(f"{n} {second.mean():8.4f} {first.mean():8.4f} {(n - 1) / (n + 1):9.4f} "
          f"{RESERVES[k]:14.2f} {with_r[k]:17.4f} {with_r[k] - second.mean():6.4f} "
          f"{1 / ((n + 1) * 2**n):14.4f}")
