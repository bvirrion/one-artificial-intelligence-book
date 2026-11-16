"""Invariant by construction: every atom sends its state and its distance to every other
atom, as radial features, and the energy is a sum over atoms. Trained on 1,000 conformers,
against the MLP with rotated copies on the same 1,000 and on 10,000."""
import equitests
import mol3d
import nets3d
import torch

types, pos, energy, _ = mol3d.sample(500, 1)
models = {"distances, 1,000": nets3d.train("distance", 1_000),
          "MLP rotated copies, 1,000": nets3d.train("mlp", 1_000, augment=True),
          "MLP rotated copies, 10,000": nets3d.train("mlp", 10_000, augment=True)}
for name, model in models.items():
    with torch.no_grad():
        error = (model(types, pos) - energy).abs().mean()
        gap = equitests.invariance_gap(model, types, pos)
    print(f"{name:27s}: test error {error:.3f}, invariance gap {gap:.1e}")
