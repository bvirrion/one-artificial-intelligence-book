"""The baseline: fingerprints (hashed counts of circular environments, plus 12 plain counts)
into gradient-boosted trees, four settings tried and chosen on validation alone (cached)."""
import numpy as np
import runs

print("settings (rate/leaves):", "  ".join(f"{lr}/{leaves}" for lr, leaves in runs.GRID))
for split in ("random", "scaffold"):
    run = runs.baseline(split)
    errs = runs.errors(run, split)
    tried = " ".join(f"{v:.3f}" for v in run["valid"].values())
    print(f"{split:8s}: validation MAE {tried}; chose {run['params'][0]}/{run['params'][1]}; "
          f"test MAE {errs.mean():.3f} eV")
spread = np.abs(runs.gaps() - runs.gaps().mean()).mean()
print(f"for scale: predicting the mean gap for every molecule errs by {spread:.3f} eV")
