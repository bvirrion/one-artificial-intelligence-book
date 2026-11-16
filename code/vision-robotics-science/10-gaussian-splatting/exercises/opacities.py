"""Exercise 6: why pruning removed 5 splats. Opacities of the grown and pruned fit: how many
fall below 0.005, 0.05 and 0.2, and the same after an opacity reset to at most 0.01 (the
paper's remedy) followed by 300 more steps."""
import _load  # noqa: F401
import numpy as np
import torch
from splats import _optimiser, fitted, nerf


def counts(model):
    o = torch.sigmoid(model.opacity_logit).detach().numpy()
    return " ".join(f"{(o < t).sum()} below {t}" for t in (0.005, 0.05, 0.2)) + f" of {len(o)}"


torch.set_num_threads(1)
model = fitted(init="surface", densify=True, prune=True)
print("fitted:", counts(model))
with torch.no_grad():
    model.opacity_logit.clamp_(max=float(np.log(0.01 / 0.99)))
opt = _optimiser(model, 1e-2)
cams = nerf.cameras()
target = torch.tensor(nerf.views(cams))
gen = torch.Generator().manual_seed(0)
for _ in range(300):
    k = int(torch.randint(0, len(cams), (1,), generator=gen))
    loss = ((model.render(cams[k]) - target[k]) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
print("reset, then 300 steps:", counts(model))
