"""Exercise 8: a stronger attack on the adversarially trained network: more steps and random restarts, an image
counted as broken if any restart breaks it."""
import common  # noqa: F401
import robust as r
import torch

_, _, x, y = r.data()
model = r.net("pgd")
for steps, restarts in ((10, 1), (40, 1), (100, 1), (100, 5)):
    right = torch.ones(len(y), dtype=torch.bool)
    for seed in range(restarts):
        adv = r.pgd(model, x, y, steps=steps, seed=seed)
        with torch.no_grad():
            right &= model(adv).argmax(1) == y
    print(f"PGD-{steps}, {restarts} restart(s): accuracy {right.float().mean():.3f}")
