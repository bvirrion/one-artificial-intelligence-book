"""The scaffold split: molecules grouped by their ring systems, the largest groups to
training, so that the test set holds ring systems the models never saw. Both models,
trained again on it (cached), against their random-split errors."""
import mols
import numpy as np
import runs

graphs, gap = runs.data()
names = [mols.scaffold(g) for g in graphs]
for split in ("random", "scaffold"):
    train, test = runs.splits()[split]
    seen = {names[i] for i in train}
    new = np.mean([names[i] not in seen for i in test])
    net = runs.trained(split)
    gnn = np.abs(mols.predict(net, [graphs[i] for i in test]) - gap[test]).mean()
    trees = np.abs(runs.baseline(split) - gap[test]).mean()
    print(f"{split:8s}: {len(test):,} to test, {new:4.0%} with a ring system unseen; "
          f"network {gnn:.3f}, trees {trees:.3f}")
