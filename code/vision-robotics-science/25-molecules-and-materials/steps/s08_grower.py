"""A graph generator: molecules grown atom by atom, each choice drawn from counts on the
8,000 training graphs after the masks of the valences, then the same three measures on
2,000 of them."""
import gen
import mols
import numpy as np
import runs
from lab import molgraphs

graphs, _ = runs.data()
train, _ = runs.splits()["random"]
grower = gen.Grower([graphs[i] for i in train])
made = [grower.grow(seed) for seed in range(2000)]
print("three grown:", "  ".join(mols.canonical(g) for g in made[:3]))
names = [mols.canonical(g) for g in made]
known = {runs.canonical()[i] for i in train}
print(f"valid {np.mean([mols.valid(mols.write(g)) for g in made]):.1%}; unique "
      f"{len(set(names)) / len(names):.1%}; novel among the unique "
      f"{len(set(names) - known) / len(set(names)):.1%}")
for name, some in (("grown", made), ("training", [graphs[i] for i in train])):
    rings = np.bincount([molgraphs.ring_count(g) for g in some], minlength=3) / len(some)
    print(f"{name:8s}: heavy atoms {np.mean([g.n for g in some]):4.1f} on average; "
          f"rings 0/1/2: {rings[0]:.0%} / {rings[1]:.0%} / {rings[2]:.0%}")
