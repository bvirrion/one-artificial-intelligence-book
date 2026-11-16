"""First price with n bidders, values uniform: the best bid of a bidder of value 0.8
against rivals who bid (n - 1)/n of their values, and both auctions' revenue."""
import numpy as np

rng = np.random.default_rng(19)
N, BIDS = 200_000, np.round(np.arange(0.0, 1.0001, 0.001), 3)
print("bidders   best bid   (n - 1)/n x 0.8   revenue: second price  first price"
      "   (n - 1)/(n + 1)")
for n in (2, 3, 4, 6, 10):
    rivals = (n - 1) / n * rng.random((N, n - 1)).max(axis=1)  # the highest rival bid
    surplus = [np.where(b > rivals, 0.8 - b, 0.0).mean() for b in BIDS]
    values = np.sort(rng.random((N, n)), axis=1)
    print(f"{n:7d} {BIDS[np.argmax(surplus)]:10.3f} {(n - 1) / n * 0.8:17.3f} "
          f"{values[:, -2].mean():22.4f} {((n - 1) / n * values[:, -1]).mean():12.4f}"
          f" {(n - 1) / (n + 1):17.4f}")
