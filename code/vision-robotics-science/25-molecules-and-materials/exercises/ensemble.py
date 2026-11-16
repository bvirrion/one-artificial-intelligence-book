"""Exercise 6: the search of s09 judged by one network, and by five networks trained from
different seeds, rating each molecule by their mean minus their spread."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import gen  # noqa: E402
import mols  # noqa: E402
import numpy as np  # noqa: E402
import runs  # noqa: E402
import search  # noqa: E402
from lab import molgraphs  # noqa: E402

graphs, gap = runs.data()
train, _ = runs.splits()["random"]
nets = [runs.trained("random", seed) for seed in range(5)]
grower = gen.Grower([graphs[i] for i in train])
made = [g for g in (grower.grow(seed) for seed in range(10_000, 30_000)) if g.n >= 12]


def single(some):
    return mols.predict(nets[0], some)


def penalised(some):
    said = np.stack([mols.predict(net, some) for net in nets])
    return said.mean(0) - said.std(0)


for name, judge in (("one network", single), ("five, mean - spread", penalised)):
    said = judge(made)
    pool = [made[k] for k in np.argsort(-said)[:50]]
    rng = np.random.default_rng(0)
    for r in range(1, 21):
        pool = search.climb(judge, pool, 1, rng)
        if r in (10, 20):
            exact = np.mean([molgraphs.huckel_gap(g) for g in pool])
            print(f"{name:20s} round {r}: judged {judge(pool).mean():.3f}, network 0 "
                  f"{single(pool).mean():.3f}, exact {exact:.3f}")
