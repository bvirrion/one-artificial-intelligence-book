"""Confidence: a head that reads each residue's vector and how spread its distances are, and
predicts that residue's lDDT, a pLDDT. Trained on 50 calibration families; on the 50 test
families, does a residue given 80 score about 80? A reliability table."""
import fold
import numpy as np
import protein
import structure
import torch

model, head, data = fold.trained(), structure.head(), fold.dataset("test")
said, got = [], []
for k in np.nonzero(data["depth"] == 1000)[0]:
    true = protein.Family(int(data["family"][k])).pos
    out = structure.predict(model, data["residue"][k], data["pair"][k])
    with torch.no_grad():
        said.append(head(out["h"], out["spread"]).numpy())
    got.append(100 * protein.lddt(out["pos"], true))
said, got = np.concatenate(said), np.concatenate(got)
print("pLDDT    residues  mean pLDDT  mean true lDDT")
for low, high in ((0, 50), (50, 70), (70, 90), (90, 101)):
    keep = (said >= low) & (said < high)
    if keep.any():
        print(f"{low:3d}-{min(high, 100):3d}  {keep.sum():8,}  {said[keep].mean():10.1f}  "
              f"{got[keep].mean():14.1f}")
print(f"mean |pLDDT - lDDT| {np.abs(said - got).mean():.1f}; correlation "
      f"{np.corrcoef(said, got)[0, 1]:.2f}")
