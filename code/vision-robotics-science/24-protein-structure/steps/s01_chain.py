"""A generated protein-like chain: 64 residues 3.8 A apart, folded into a compact walk, and
its contact map, the pairs of residues closer than 8 A. Generated, not a real protein."""
import numpy as np
import protein

fam = protein.Family(2000)
pos, contact = fam.pos, fam.contact
steps = np.linalg.norm(pos[1:] - pos[:-1], axis=1)
print(f"{len(pos)} residues, steps {steps.min():.2f} to {steps.max():.2f} A, "
      f"radius of gyration {np.sqrt((pos ** 2).sum(1).mean()):.1f} A")
gap = np.abs(np.arange(64)[:, None] - np.arange(64)[None])
for low, name in ((1, "all"), (6, "at least 6 apart"), (12, "at least 12 apart")):
    print(f"pairs in contact, {name:17s}: {int((contact & (gap >= low)).sum() // 2)}")
row = "".join("#" if c else "." for c in contact[10, :40])
print(f"residue 10 against residues 0-39: {row}")
