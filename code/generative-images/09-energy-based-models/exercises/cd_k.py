"""Exercise 5: CD-k with k = 1, 10 and 50 Langevin steps from the data."""
import _path  # noqa: F401
from s06_cd import contrastive, evaluate, train

for k in (1, 10, 50):
    ll, truth, modes, quality = evaluate(train(lambda x, s, g, k=k: contrastive(x, s, g, k=k)))
    print(f"CD-{k:<2d}: test log-likelihood {ll:.3f} (truth {truth:.3f}); long chains: modes {modes},"
          f" near a cluster {quality:.3f}")
