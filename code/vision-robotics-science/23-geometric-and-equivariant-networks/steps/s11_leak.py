"""The bug: the EGNN of s07 with each atom's absolute position added to its first state. Its
test error is worse, which could have many causes; the invariance test names this one."""
import equitests
import mol3d
import nets3d
import torch

types, pos, energy, _ = mol3d.sample(500, 1)
for name, model in (("EGNN", nets3d.train("egnn", 1_000)),
                    ("EGNN with the leak", nets3d.train("egnn", 1_000, leak=True))):
    with torch.no_grad():
        error = (model(types, pos) - energy).abs().mean()
        gap = equitests.invariance_gap(model, types, pos)
    print(f"{name:18s}: test error {error:.3f}, invariance gap {gap:.1e}")
