"""Learning curves: the MLP with rotated copies, the distance network and the EGNN, each
trained on 100, 1,000 and 10,000 conformers for the same 3,000 steps."""
import mol3d
import nets3d
import torch

types, pos, energy, _ = mol3d.sample(500, 1)
for kind, augment, name in (("mlp", True, "MLP, rotated copies"), ("distance", False,
                            "distances"), ("egnn", False, "EGNN")):
    errors = []
    for n in (100, 1_000, 10_000):
        model = nets3d.train(kind, n, augment=augment)
        with torch.no_grad():
            errors.append(f"{(model(types, pos) - energy).abs().mean():.3f}")
    print(f"{name:20s}: test error at 100, 1,000, 10,000: {', '.join(errors)}")
