"""Exercise 5: what the baseline uses. The trees with the chosen settings, given only the 12
plain counts, and only the hashed environments, on the scaffold split (a few minutes); the
validation error, which may be used to choose, and the test error, which may not."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import qm9  # noqa: E402
import runs  # noqa: E402

train, valid, test = qm9.split("scaffold")
x, y = runs.fingerprints(), runs.gaps()
lr, leaves = runs.baseline("scaffold")["params"]
for name, cols in (("12 counts only", slice(2048, None)), ("environments only", slice(0, 2048))):
    model = runs.trees(lr, leaves).fit(x[train][:, cols], y[train])
    v = np.abs(model.predict(x[valid][:, cols]) - y[valid]).mean()
    t = np.abs(model.predict(x[test][:, cols]) - y[test]).mean()
    print(f"{name:18s}: validation {v:.3f} eV, test {t:.3f} eV")
base = runs.baseline("scaffold")
v = np.abs(np.array(base["pred"])[valid] - y[valid]).mean()
print(f"{'both (the baseline)':18s}: validation {v:.3f} eV, test "
      f"{runs.errors(base, 'scaffold').mean():.3f} eV")
