"""Exercise 4: the amortisation gap after 100, 300 and 1000 refinement steps."""
import _path  # noqa: F401
import torch
from s01_ae_recall import fashion
from s05_train import trained
from s13_gap import elbo_of, refine

_, _, vx, _ = fashion()
model, _ = trained()
x = vx[:200]
with torch.no_grad():
    amortised = elbo_of(model, x, *model.encode(x), torch.Generator().manual_seed(1), 200)
for steps in (100, 300, 1000):
    better = refine(model, x, steps=steps)
    with torch.no_grad():
        refined = elbo_of(model, x, *better, torch.Generator().manual_seed(1), 200)
    print(f"{steps:5d} steps: amortisation gap {(refined - amortised).mean():.2f} nats")
