"""Exercise 8: short-run training with k = 5, 20 and 80 steps from noise; chains of k and of 2,000
steps from the trained model."""
import _path  # noqa: F401
from s06_cd import evaluate, train
from s09_short_run import chains, short_run

for k in (5, 20, 80):
    energy = train(short_run(k=k))
    ll = evaluate(energy)[0]
    a, b = chains(energy, k), chains(energy, 2000)
    print(f"k {k:2d}: test log-likelihood {ll:.3f}; chains of k steps: modes {a['modes']}, near"
          f" {a['quality']:.3f}; of 2,000: modes {b['modes']}, near {b['quality']:.3f}")
