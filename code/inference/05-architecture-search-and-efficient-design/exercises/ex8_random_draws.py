"""Exercise 8: random search of 10 from the 42, drawn 10,000 times from the cached results: how often it finds the
best, and the distribution of what it finds."""
import random

from lab.nas import space, trained

losses = sorted(r["loss"] for r in trained(space(), budget=1.0))
rng = random.Random(1)
found = [min(rng.sample(losses, 10)) for _ in range(10_000)]
ranks = [losses.index(x) + 1 for x in found]
print(f"best of the 42: {losses[0]:.4f}; best of 10, mean over draws: {sum(found) / len(found):.4f}")
for k in (1, 3, 5):
    print(f"a draw of 10 contains one of the top {k}: {sum(r <= k for r in ranks) / len(ranks):.3f}")
print(f"worst best-of-10 in 10,000 draws: {max(found):.4f} (rank {max(ranks)})")
