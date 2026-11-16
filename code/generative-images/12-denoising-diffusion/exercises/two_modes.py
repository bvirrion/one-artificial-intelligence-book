"""Exercise 6: the same model and training on two clusters of weights 0.8 and 0.2: the share
of samples on the heavy one."""
import _path  # noqa: F401
import torch
from lab.toy2d import mixture
from s05_network import Denoiser
from s06_train import loss
from s07_sample import sample

TWO = mixture("two_modes")
model, g = Denoiser(), torch.Generator().manual_seed(0)
opt = torch.optim.Adam(model.parameters(), 1e-3)
for _ in range(4000):
    value = loss(model, TWO.sample(512, g), g)
    opt.zero_grad()
    value.backward()
    opt.step()
x, _ = sample(model.eval(), 4000, torch.Generator().manual_seed(1))
left = float((x[:, 0] < 0).double().mean())
print(f"share on the heavy cluster: {left:.3f} (truth 0.800); true samples"
      f" {float((TWO.sample(4000, g)[:, 0] < 0).double().mean()):.3f}")
