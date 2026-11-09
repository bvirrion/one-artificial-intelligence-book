"""Exercise 10.6: when does a pool of 4096 blocks run dry if one request in 100 is never released? Predicted from the
mean blocks per request, then simulated on 20 seeds."""
import numpy as np
from lab.trace import lengths

POOL, BT, EVERY = 4096, 16, 100
mean_blocks = np.mean([-(-(p + o) // BT) for p, o in lengths(100_000, "chat", seed=99, block=2048)])
print(f"mean blocks per request {mean_blocks:.2f}: predicted dry after {POOL / mean_blocks:.0f} leaks, "
      f"about request {EVERY * POOL / mean_blocks:,.0f}")
dry = []
for seed in range(20):
    free, n = POOL, 0
    for p, o in lengths(200_000, "chat", seed=seed, block=2048):
        n += 1
        need = -(-(p + o) // BT)
        if need > free:
            break
        if n % EVERY == 0:
            free -= need
    dry.append(n)
print(f"simulated: first failure at request {np.mean(dry):,.0f} on average, "
      f"from {min(dry):,} to {max(dry):,} over 20 seeds")
