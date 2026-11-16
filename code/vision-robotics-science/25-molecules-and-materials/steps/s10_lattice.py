"""A material: 300 generated cells of a periodic lattice, the network trained on each
site's energy, once with the bonds that wrap around the cell's edges and once without;
errors on 100 other cells, by where the site sits in the cell."""
import lattice
import numpy as np

train = [lattice.cell(seed) for seed in range(300)]
test = [lattice.cell(seed) for seed in range(1000, 1100)]
truth = np.stack([lattice.energies(c) for c in test])
where = lattice.border()
print(f"cell of {lattice.SIDE} x {lattice.SIDE} sites: {lattice.edges(True).shape[1] // 2} "
      f"bonds with the wrap-around, {lattice.edges(False).shape[1] // 2} without")
for wrap in (True, False):
    net = lattice.fit(train, wrap)
    miss = lattice.predict(net, test, wrap) - truth
    site = [np.abs(miss[:, where == k]).mean() for k in (0, 1, 2)]
    print(f"{'with' if wrap else 'without':7s} wrap: site error inside {site[0]:.3f}, edge "
          f"{site[1]:.3f}, corner {site[2]:.3f}; cell energy {np.abs(miss.sum(1)).mean():.3f}")
