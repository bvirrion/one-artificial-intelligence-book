"""Confident and wrong: the same head on shallow alignments, 30 and 100 sequences, which it
never saw in calibration. The mean of what it says against the mean of what is true, and the
residues it calls confident, pLDDT above 70, whose true lDDT is below 50."""
import fold
import numpy as np
import protein
import structure
import torch

model, head, data = fold.trained(), structure.head(), fold.dataset("test")
for depth in (1000, 300, 100, 30):
    said, got = [], []
    for k in np.nonzero(data["depth"] == depth)[0]:
        true = protein.Family(int(data["family"][k])).pos
        out = structure.predict(model, data["residue"][k], data["pair"][k])
        with torch.no_grad():
            said.append(head(out["h"], out["spread"]).numpy())
        got.append(100 * protein.lddt(out["pos"], true))
    said, got = np.concatenate(said), np.concatenate(got)
    wrong = ((said > 70) & (got < 50)).mean()
    print(f"depth {depth:5,}: mean pLDDT {said.mean():5.1f}, mean lDDT {got.mean():5.1f}; "
          f"confident and wrong {wrong:.1%}")
