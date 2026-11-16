"""A small attention model: each residue attends to the others, steered by what the alignment
says about the pair, and a pair track predicts the distance of every pair in 9 bins, a
distogram. Trained on 200 families, tested on 50 others, against MI with APC alone."""
import fold
import numpy as np
import protein
import torch

model, data = fold.trained(), fold.dataset("test")
print(f"{sum(p.numel() for p in model.parameters()):,} parameters, trained on 600 alignments "
      f"of 200 families")
for depth in (1000, 300, 100, 30):
    rows = []
    for k in np.nonzero(data["depth"] == depth)[0]:
        contact = protein.Family(int(data["family"][k])).contact
        with torch.no_grad():
            logits, _ = model(torch.tensor(data["residue"][k])[None],
                              torch.tensor(data["pair"][k])[None])
        p, apc = fold.contact_prob(logits[0]).numpy(), data["pair"][k][..., 0]
        rows.append([protein.precision(apc, contact), protein.precision(p, contact),
                     protein.precision(apc, contact, top=64),
                     protein.precision(p, contact, top=64)])
    m = np.mean(rows, 0)
    print(f"depth {depth:5,}: at L/5 APC {m[0]:.2f}, model {m[1]:.2f}; at L APC {m[2]:.2f}, "
          f"model {m[3]:.2f}")
