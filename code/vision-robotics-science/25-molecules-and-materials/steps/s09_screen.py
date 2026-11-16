"""Goal-directed generation, for a high gap in molecules of at least 12 heavy atoms. First a
screen: grow 20,000, predict with the network of s04, keep the top 1 %. Then a search:
from the 50 best, 20 rounds of hill climbing on the prediction. Exact gaps for both."""
import gen
import mols
import numpy as np
import runs
import search
from lab import molgraphs

graphs, gap = runs.data()
train, test = runs.splits()["random"]
net = runs.trained("random")
grower = gen.Grower([graphs[i] for i in train])
made = [g for g in (grower.grow(seed) for seed in range(10_000, 30_000)) if g.n >= 12]


def report(name, some):
    said = mols.predict(net, some)
    exact = np.array([molgraphs.huckel_gap(g) for g in some])
    print(f"{name:26s}: predicted {said.mean():.3f}, exact {exact.mean():.3f}")


said = mols.predict(net, made)
top = [made[k] for k in np.argsort(-said)[: len(made) // 100]]
report(f"screen, top {len(top)} of {len(made):,}", top)
pool, rng = top[:50], np.random.default_rng(0)
for r in range(1, 21):
    pool = search.climb(lambda some: mols.predict(net, some), pool, 1, rng)
    if r % 5 == 0:
        report(f"search, round {r:2d}", pool)
big = [i for i in test if graphs[i].n >= 12]
err = np.abs(mols.predict(net, [graphs[i] for i in big]) - gap[big]).mean()
print(f"the network's test error on molecules of 12 atoms or more: {err:.3f}")
