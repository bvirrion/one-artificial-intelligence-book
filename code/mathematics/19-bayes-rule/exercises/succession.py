"""Laplace's rule, (h + 1) / (n + 2), against the frequency of heads on the next flip."""
import numpy as np

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    coins = rng.random(2_000_000)
    flips = rng.random((2_000_000, 11)) < coins[:, None]
    heads = flips[:, :10].sum(axis=1)
    print(" h   coins   next is heads   (h + 1) / 12")
    for h in (0, 1, 5, 9, 10):
        keep = heads == h
        print(f"{h:>2}  {keep.sum():>6}   {flips[keep, 10].mean():>13.4f}   {(h + 1) / 12:>12.4f}")
