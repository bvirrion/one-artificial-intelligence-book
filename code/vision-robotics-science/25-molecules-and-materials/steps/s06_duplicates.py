"""Copies across the split. The generator draws some molecules more than once, numbered
differently each time, so the random split puts copies on both sides; the canonical
string finds them. Errors on test molecules with and without a copy in training, then a
split that keeps every copy on one side (trained again, cached)."""
import mols
import numpy as np
import runs

graphs, gap = runs.data()
names = runs.canonical()
train, test = runs.splits()["random"]
seen = {names[i] for i in train}
copy = np.array([names[i] in seen for i in test])
written = [mols.write(g) for g in graphs]
as_numbered = {written[i] for i in train}
same_string = sum(written[i] in as_numbered for i in test)
print(f"random split: {copy.sum()} of {len(test):,} test molecules have a copy in training")
print(f"  of them, found by comparing the strings as numbered: {same_string}")
for name, pred in (("graph network", mols.predict(runs.trained("random"),
                                                  [graphs[i] for i in test])),
                   ("boosted trees", runs.baseline("random"))):
    err = np.abs(pred - gap[test])
    print(f"  {name}: error {err[copy].mean():.3f} with a copy, "
          f"{err[~copy].mean():.3f} without")
train, test = runs.splits()["grouped"]
err = np.abs(mols.predict(runs.trained("grouped"), [graphs[i] for i in test]) - gap[test])
print(f"copies kept together: graph network {err.mean():.3f}, boosted trees "
      f"{np.abs(runs.baseline('grouped') - gap[test]).mean():.3f}")
