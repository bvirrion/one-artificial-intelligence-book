"""The split. 50 families, five alignments of each, 250 in all; the same model trained on four
fifths of them, split at random or by family, and tested on the rest. At random, every
test family has four alignments in training."""
import fold
import numpy as np
import protein
import torch

data = fold.dataset("leak")
for split in ("random", "family"):
    model = fold.trained(data="leak", split=split)
    _, test = fold._split(data, split)
    rows = []
    for k in test:
        contact = protein.Family(int(data["family"][k])).contact
        with torch.no_grad():
            logits, _ = model(torch.tensor(data["residue"][k])[None],
                              torch.tensor(data["pair"][k])[None])
        p = fold.contact_prob(logits[0]).numpy()
        rows.append([protein.precision(p, contact), protein.precision(p, contact, top=64)])
    m = np.mean(rows, 0)
    seen = np.isin(data["family"][test], data["family"][fold._split(data, split)[0]]).mean()
    print(f"split {split:6s}: test families seen in training {seen:.0%}; precision at L/5 "
          f"{m[0]:.2f}, at L {m[1]:.2f}")
