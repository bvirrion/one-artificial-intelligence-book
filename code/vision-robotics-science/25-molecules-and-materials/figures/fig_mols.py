"""Figure data for chapter 25: both models' test errors on both splits, the network over five
training seeds (splits.csv; the trees are deterministic); the two generators' validity,
uniqueness and novelty (generators.csv); and the screen's predictions against the exact
gaps for grown molecules of 12 atoms or more, 1,000 at random, the top 1 % and the pool
after 20 rounds of search (screen_all.csv, screen_top.csv, screen_search.csv).
The networks are cached by runs.py."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import gen  # noqa: E402
import mols  # noqa: E402
import numpy as np  # noqa: E402
import runs  # noqa: E402
import search  # noqa: E402
from lab import molgraphs  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


graphs, gap = runs.data()
rows = []
for k, split in enumerate(("random", "scaffold")):
    _, test = runs.splits()[split]
    part = [graphs[i] for i in test]
    nets = [np.abs(mols.predict(runs.trained(split, seed), part) - gap[test]).mean()
            for seed in range(5)]
    trees = np.abs(runs.baseline(split) - gap[test]).mean()
    rows.append([k, f"{np.mean(nets):.4f}", f"{np.std(nets):.4f}", f"{trees:.4f}", "0"])
write("splits.csv", ["k", "gnn", "gnn_sd", "trees", "trees_sd"], rows)

train, _ = runs.splits()["random"]
known = {runs.canonical()[i] for i in train}


def measures(names, total):
    return [len(names) / total, len(set(names)) / len(names),
            len(set(names) - known) / len(set(names))]


samples = gen.sample_strings(gen.chars(), 2000)
strings = measures([mols.canonical(mols.parse(s)) for s in samples if mols.valid(s)], 2000)
grower = gen.Grower([graphs[i] for i in train])
made = [grower.grow(seed) for seed in range(2000)]
grown = measures([mols.canonical(g) for g in made], 2000)
write("generators.csv", ["k", "strings", "grower"],
      [[k, f"{a:.4f}", f"{b:.4f}"] for k, (a, b) in enumerate(zip(strings, grown, strict=True))])

net = runs.trained("random")
made = [g for g in (grower.grow(seed) for seed in range(10_000, 30_000)) if g.n >= 12]
said = mols.predict(net, made)
exact = np.array([molgraphs.huckel_gap(g) for g in made])
top = np.argsort(-said)[: len(made) // 100]
some = np.random.default_rng(1).choice(len(made), 1000, replace=False)
write("screen_all.csv", ["said", "exact"], [[f"{said[i]:.4f}", f"{exact[i]:.4f}"] for i in some])
write("screen_top.csv", ["said", "exact"], [[f"{said[i]:.4f}", f"{exact[i]:.4f}"] for i in top])
pool, rng = [made[k] for k in top[:50]], np.random.default_rng(0)
for _ in range(20):
    pool = search.climb(lambda some: mols.predict(net, some), pool, 1, rng)
write("screen_search.csv", ["said", "exact"],
      [[f"{p:.4f}", f"{molgraphs.huckel_gap(g):.4f}"] for g, p in zip(pool, mols.predict(net, pool),
                                                                      strict=True)])
