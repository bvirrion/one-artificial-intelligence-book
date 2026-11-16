"""Augmentation: the same MLP, each training molecule turned by a fresh random rotation,
trained on 1,000 and on 10,000 conformers; the test error and the gap under rotation."""
import equitests
import mol3d
import nets3d
import torch

types, pos, energy, _ = mol3d.sample(500, 1)
for n in (1_000, 10_000):
    for augment in (False, True):
        model = nets3d.train("mlp", n, augment=augment)
        with torch.no_grad():
            error = (model(types, pos) - energy).abs().mean()
            change = equitests.rotation_change(model, types, pos)
        print(f"{n:6,} conformers, {'rotated copies' if augment else 'as generated  '}: "
              f"test error {error:.3f}, change under rotation {change:.3f}")
