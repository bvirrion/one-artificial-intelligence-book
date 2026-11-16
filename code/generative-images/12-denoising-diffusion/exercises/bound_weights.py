"""Exercise 7: train with the bound's weights lambda_k (rescaled to average 1 over k) instead
of the simple loss's equal weights; sample and audit."""
import _path  # noqa: F401
import torch
from s01_forward import RING, T
from s02_closed_form import q_sample
from s05_network import Denoiser
from s07_sample import report, sample
from s10_bound import WEIGHT

w = torch.cat([WEIGHT[:1], WEIGHT])  # step 1 takes step 2's weight
w = (w / w.mean()).float()
model, g = Denoiser(), torch.Generator().manual_seed(0)
opt = torch.optim.Adam(model.parameters(), 1e-3)
for _ in range(4000):
    x0, k = RING.sample(512, g), torch.randint(1, T + 1, (512,), generator=g)
    noise = torch.randn(512, 2, generator=g, dtype=torch.float64)
    err = ((model(q_sample(x0, k, noise), k / T) - noise.float()) ** 2).sum(1)
    value = (w[k - 1] * err).mean()
    opt.zero_grad()
    value.backward()
    opt.step()
x, _ = sample(model.eval(), 4000, torch.Generator().manual_seed(1))
print(f"weight of step 1 over step 1000: {w[0] / w[-1]:.1f}")
print("bound-weighted:", report(x))
