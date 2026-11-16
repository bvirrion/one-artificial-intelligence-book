"""Exercise 8: T = 100 with betas from 1e-3 to 0.2, through lab.diffusion, same network and
training budget; then the same model sampled in 100 steps."""
import _path  # noqa: F401
import torch
from lab.diffusion import ddpm_sample, diffusion_loss, linear_schedule
from s01_forward import RING
from s05_network import Denoiser
from s07_sample import report

S = linear_schedule(100, beta_1=1e-3, beta_T=0.2)
model, g = Denoiser(), torch.Generator().manual_seed(0)
opt = torch.optim.Adam(model.parameters(), 1e-3)
for _ in range(4000):
    value = diffusion_loss(model, S, RING.sample(512, g), g)
    opt.zero_grad()
    value.backward()
    opt.step()
print(f"alpha_bar at T: {S.alpha_bar[-1]:.2e}")
x = ddpm_sample(model.eval(), S, (4000, 2), torch.Generator().manual_seed(1))
print("T = 100:", report(x))
