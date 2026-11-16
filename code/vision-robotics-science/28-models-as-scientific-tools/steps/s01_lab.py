"""The simulated laboratory: 1,000 generated candidates, an exact property measured with
noise, one candidate an hour. What counts as a hit: a candidate in the top 1 %."""
import numpy as np
import simlab

lab = simlab.Lab()
drawn = simlab.Lab(distinct=False)
print(f"{lab.draws:,} molecules drawn for 1,000 different ones; the first 1,000 drawn "
      f"hold {len(set(drawn.keys))}")
print(f"{len(lab.truth):,} candidates, {len(np.unique(lab.x.round(6), axis=0))} distinct "
      f"descriptor rows of {lab.x.shape[1]} numbers")
print(f"property: mean {lab.truth.mean():.3f}, spread {lab.truth.std():.3f}, best "
      f"{lab.truth.max():.3f}")
print(f"hits: {lab.hits.sum()} candidates at or above {lab.truth[lab.hits].min():.3f}")
rng = np.random.default_rng(0)
best = int(np.argmax(lab.truth))
print(f"candidate {best}, {lab.graphs[best].n} atoms: true {lab.truth[best]:.3f}; measured "
      + ", ".join(f"{lab.measure(best, rng):.3f}" for _ in range(3)))
