"""Exercise 8: the two networks of s10, trained on 6 x 6 cells, applied to 10 x 10 cells."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import lattice  # noqa: E402
import numpy as np  # noqa: E402

train = [lattice.cell(seed) for seed in range(300)]
nets = {wrap: lattice.fit(train, wrap) for wrap in (True, False)}
lattice.SIDE = 10                                       # every function reads it when called
test = [lattice.cell(seed) for seed in range(1000, 1100)]
truth, where = np.stack([lattice.energies(c) for c in test]), lattice.border()
for wrap, net in nets.items():
    miss = np.abs(lattice.predict(net, test, wrap) - truth)
    print(f"10 x 10, {'with' if wrap else 'without':7s} wrap: inside "
          f"{miss[:, where == 0].mean():.3f}, edge {miss[:, where == 1].mean():.3f}, "
          f"corner {miss[:, where == 2].mean():.3f}")
