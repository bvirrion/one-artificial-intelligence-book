"""Exercise 6: how unevenly 32 single-stripe files land on 16 servers, over many seeds, against the arithmetic."""
import numpy as np

SERVERS, CLIENTS, SEEDS = 16, 32, 10_000

rng = np.random.default_rng(0)
for stripes in (1, 2, 4, 8, 16):
    worst = []
    for _ in range(SEEDS):
        load = np.zeros(SERVERS)
        for f in rng.integers(0, SERVERS, CLIENTS):
            load[(f + np.arange(stripes)) % SERVERS] += 1 / stripes
        worst.append(load.max())
    worst = np.array(worst)
    print(f"stripes {stripes:2d}: busiest server holds {worst.mean():.2f} files on average (perfect balance 2.00), "
          f"aggregate {CLIENTS / worst.mean():.1f} GB/s; P(busiest >= 4 files) = {(worst >= 4 - 1e-9).mean():.3f}")
