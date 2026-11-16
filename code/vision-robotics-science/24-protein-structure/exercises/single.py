"""Exercise 4: one sequence, no alignment. The model of s06, given the features of a single
sequence of each test family (its profile is that sequence; its MI carries no signal),
against a guess from chain separation alone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import fold  # noqa: E402
import numpy as np  # noqa: E402
import protein  # noqa: E402
import torch  # noqa: E402

model = fold.trained()
rows = []
for seed in range(2000, 2050):
    fam = protein.Family(seed)
    with np.errstate(invalid="ignore"):                   # one row: every MI is 0, APC 0 / 0
        residue, pair = fold.features(fam.sample(1000, 0)[:1])
    pair = np.nan_to_num(pair)                              # no signal, as zeros
    with torch.no_grad():
        logits, _ = model(torch.tensor(residue)[None], torch.tensor(pair)[None])
    gap = np.abs(np.arange(64)[:, None] - np.arange(64)[None])
    near = -gap + 1e-3 * np.random.default_rng(seed).random((64, 64))     # nearest first
    i, j = np.triu_indices(64, protein.SEP)
    rows.append([protein.precision(fold.contact_prob(logits[0]).numpy(), fam.contact),
                 protein.precision(near, fam.contact), fam.contact[i, j].mean()])
m = np.mean(rows, 0)
print(f"one sequence: model {m[0]:.2f} at L/5; nearest in the chain {m[1]:.2f}; "
      f"a random pair {m[2]:.2f}")
