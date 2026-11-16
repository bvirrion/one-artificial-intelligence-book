"""Volume rendering of the same ray by quadrature: each sample's alpha from its density and
step, the transmittance as a running product, the weights, the colour and the expected
depth, against the ray caster's first surface."""
import numpy as np
import torch
from lab.camera import cast
from nerf import SCENE, all_rays, cameras, composite, samples, two_spheres

o, d = all_rays([cameras()[0]])
ray = 16 * 32 + 12
t = samples(1, 64)
sigma, rgb = two_spheres(o[ray] + t[0, :, None] * d[ray])
colour, w = composite(sigma[None], rgb[None], t)
delta = (t[0, 1] - t[0, 0]).item()
alpha = 1 - torch.exp(-sigma * delta)
trans = torch.cat([torch.ones(1), torch.cumprod(1 - alpha, 0)[:-1]])
k = int(torch.argmax((sigma > 0).int()))
for i in range(k - 1, k + 4):
    print(f"sample {i}: t {t[0, i]:.3f}  alpha {alpha[i]:.3f}  transmittance {trans[i]:.3f}"
          f"  weight {w[0, i]:.3f}")
print(f"weights sum to {w.sum():.4f}; colour {np.round(colour[0].tolist(), 3).tolist()}")
_, dist = cast(SCENE, o[ray:ray + 1].double().numpy(), d[ray:ray + 1].double().numpy())
print(f"expected depth {(w[0] * t[0]).sum() / w.sum():.3f} m; the ray caster {dist[0]:.3f} m")
