"""Ablations on the scaffold split, three seeds each: the depth, how messages are combined,
and how the atoms are pooled into one vector, one change at a time from the default."""
import numpy as np
import runs

CHANGES = [("default (4 layers, sum, sum and mean)", {}), ("1 layer", {"layers": 1}),
           ("2 layers", {"layers": 2}), ("6 layers", {"layers": 6}),
           ("mean of messages", {"how": "mean"}), ("max of messages", {"how": "max"}),
           ("pool by sum only", {"pool": "sum"}), ("pool by mean only", {"pool": "mean"})]
trees = runs.errors(runs.baseline("scaffold"), "scaffold").mean()
print(f"trees {trees:.3f} eV")
for name, change in CHANGES:
    maes = [runs.errors(runs.network("scaffold", s, **change), "scaffold").mean()
            for s in range(3)]
    print(f"{name:38s}: {np.mean(maes):.3f} (seeds {min(maes):.3f} to {max(maes):.3f})")
