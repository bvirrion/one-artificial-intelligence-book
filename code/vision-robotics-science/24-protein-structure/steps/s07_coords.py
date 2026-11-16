"""From a distogram to coordinates: the expected distance of every pair, weighted by how sure
the distogram is, and points moved by gradient descent until their distances match. First
from a straight line; then from classical scaling, which places the points from the
distances in one eigendecomposition. RMSD after the best rotation, then with a mirror too."""
import fold
import numpy as np
import protein
import structure

model, data = fold.trained(), fold.dataset("test")
for start in ("line", "mds"):
    rows = []
    for k in np.nonzero(data["depth"] == 1000)[0]:
        true = protein.Family(int(data["family"][k])).pos
        out = structure.predict(model, data["residue"][k], data["pair"][k], start=start)
        pos = out["pos"]
        rows.append([protein.kabsch_rmsd(pos, true),
                     protein.kabsch_rmsd(pos, true, mirror=True)])
    rot, mir = np.array(rows).T
    mirrored = mir < rot - 1.0
    print(f"from {start:4s}: median RMSD {np.median(rot):4.1f} A, with a mirror allowed "
          f"{np.median(mir):4.1f} A; mirror images {mirrored.sum()} of 50")
