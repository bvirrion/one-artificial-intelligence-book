"""Adding what the gap depends on: the 3D positions, as distances (invariant to rotation),
on every bond and on every other pair of heavy atoms closer than 3 angstrom. Five seeds on
each split, the acceptance test again; and how many edges each kind of graph has."""
import molnet
import numpy as np
import qm9
import runs
from accept import acceptance

test = [qm9.load()[i] for i in qm9.split("scaffold")[2]]
edges = [np.mean([len(molnet.edge_list(m, geo)[0]) for m in test]) for geo in (False, True)]
print(f"edges per test molecule: {edges[0]:.1f} bonds, {edges[1]:.1f} with distances")
for split in ("random", "scaffold"):
    trees = runs.errors(runs.baseline(split), split)
    flat = np.mean([runs.errors(runs.network(split, s), split).mean() for s in range(5)])
    nets = [runs.errors(runs.network(split, s, geo=True), split) for s in range(5)]
    passed, rows = acceptance(trees, nets)
    maes = np.array([e.mean() for e in nets])
    print(f"{split}: trees {trees.mean():.3f}, graph {flat:.3f}, graph with distances "
          f"{maes.mean():.3f} (seeds {maes.min():.3f} to {maes.max():.3f})")
    low = min(r[1] for r in rows)
    print(f"  margin {1 - maes.mean() / trees.mean():4.0%}; worst seed's interval starts at "
          f"{low:+.3f}; acceptance {'PASS' if passed else 'FAIL'}")
