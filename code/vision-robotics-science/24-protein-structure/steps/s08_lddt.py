"""lDDT: for every pair of residues within 15 A in the true structure, is the predicted
distance within 0.5, 1, 2 and 4 A of the true one? No superposition, so a mirror image,
whose distances are all right, scores as well as the structure."""
import fold
import numpy as np
import protein
import structure

model, data = fold.trained(), fold.dataset("test")
rows = []
for k in np.nonzero(data["depth"] == 1000)[0]:
    true = protein.Family(int(data["family"][k])).pos
    pred = structure.predict(model, data["residue"][k], data["pair"][k])["pos"]
    rows.append([protein.kabsch_rmsd(pred, true),
                 protein.kabsch_rmsd(pred, true, mirror=True),
                 100 * protein.lddt(pred, true).mean()])
rot, mir, score = np.array(rows).T
mirrored = mir < rot - 1.0
for name, keep in (("mirror images", mirrored), ("the others", ~mirrored)):
    print(f"{name:13s}: {keep.sum():2d} families, median RMSD {np.median(rot[keep]):4.1f} A, "
          f"with a mirror {np.median(mir[keep]):4.1f} A, "
          f"median lDDT {np.median(score[keep]):.0f}")
true = protein.Family(2000).pos
flipped = true * np.array([-1.0, 1.0, 1.0])
print(f"the true structure's own mirror: RMSD {protein.kabsch_rmsd(flipped, true):.1f} A, "
      f"lDDT {100 * protein.lddt(flipped, true).mean():.0f}")
