"""Exercise 8 and the weekend problem: the cost of a prediction on this laptop, one thread,
for 2,000 new molecules, from the table's rows to the gaps, features included."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import molnet  # noqa: E402
import qm9  # noqa: E402
import runs  # noqa: E402

torch.set_num_threads(1)
mols = qm9.load()
train, _, test = qm9.split("scaffold")
x, y = runs.fingerprints(), runs.gaps()
lr, leaves = runs.baseline("scaffold")["params"]
trees = runs.trees(lr, leaves).fit(x[train], y[train])
net = molnet.fit([mols[i] for i in train[:500]], [mols[i] for i in test[:100]], 10, 0, check=5)
new = [qm9.Mol(m.atoms, m.h, m.bonds, m.pos, m.gap, m.smiles) for m in (mols[i] for i in test)]
begin = time.perf_counter()
trees.predict(np.stack([qm9.fingerprint(m) for m in new]))
t_trees = time.perf_counter() - begin
begin = time.perf_counter()
molnet.predict(net, new)
t_net = time.perf_counter() - begin
print(f"trees: {1e3 * t_trees / len(new):.2f} ms a molecule; graph: {1e3 * t_net / len(new):.2f} "
      "ms a molecule (laptop, one thread)")
