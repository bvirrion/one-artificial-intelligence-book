import numpy as np
from bench import benchmark
from population import matrix, population
from scipy.stats import spearmanr

models = population()
old = matrix(benchmark(seed=1), models).mean(axis=1)
again = matrix(benchmark(seed=2), models).mean(axis=1)  # the recipe, drawn again
# The recipe written up again by someone else: "words of the vocabulary", taken this time
# from the held-out list.
new = matrix(benchmark(seed=2, new_words=1.0, name="new"), models).mean(axis=1)
for m, o, a, n in zip(models, old, again, new, strict=True):
    print(f"{m.name:<7} original {o:.3f}  drawn again {a - o:+.3f}  new words {n - o:+.3f}")
for name, s in (("drawn again", again), ("new words", new)):
    slope, offset = np.polyfit(old, s, 1)
    print(f"{name:<11} mean change {np.mean(s - old):+.3f}, {np.sum(s < old):2} of 12 drop, "
          f"rank correlation {spearmanr(old, s)[0]:.3f}, fit {slope:.2f} x {offset:+.3f}")
