"""Exercise 2: what forgetting the scale does to the schedule, for three first stages. The
signal-to-noise ratio of every step is multiplied by the latents' variance."""
import math

import _path  # noqa: F401
from lab.diffusion import prior_kl
from s02_first_stage import latents
from s04_unscaled import T, rescaled

s = rescaled(T)
snr = s.snr()
for beta in (0.0, 0.001, 0.01):
    z = latents(beta)[:2000]
    v = float(z.var())
    half = int((snr * v >= 1).nonzero().max())  # last step where signal still outweighs noise
    print(f"beta {beta:5}: variance {v:6.3f}, log SNR shift {math.log(v):+.3f};"
          f" signal > noise until step {half} (scaled: {int((snr >= 1).nonzero().max())})")
    raw, unit = prior_kl(s, z).mean(), prior_kl(s, z / v ** 0.5).mean()
    print(f"             prior KL per image: {raw:.4f} nats raw, {unit:.4f} scaled")
