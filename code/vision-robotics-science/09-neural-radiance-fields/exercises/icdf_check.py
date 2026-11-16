"""Exercise 6: inverse-CDF sampling against the weights it should follow: s02's ray through
the spheres made a thin fog (density 2 per metre), 16 coarse samples, 100,000 fine samples;
the share falling in each coarse bin against that bin's normalised weight."""
import _load  # noqa: F401
import numpy as np
import torch
from nerf import FAR, NEAR, all_rays, cameras, composite, inverse_cdf, samples, two_spheres

o, d = all_rays([cameras()[0]])
ray = 16 * 32 + 12
t = samples(1, 16)
_, w = composite(*two_spheres(o[ray] + t[0, :, None] * d[ray], density=2.0), t)
fine = inverse_cdf(t, w, 100_000, torch.Generator().manual_seed(0))[0].numpy()
edges = np.concatenate([[NEAR], ((t[0, 1:] + t[0, :-1]) / 2).numpy(), [FAR]])
share = np.histogram(fine, edges)[0] / len(fine)
target = ((w[0] + 1e-5) / (w[0] + 1e-5).sum()).numpy()
for i in np.argsort(-target)[:3]:
    print(f"bin {i} ({edges[i]:.2f} to {edges[i + 1]:.2f} m): weight {target[i]:.4f},"
          f" share of fine samples {share[i]:.4f}")
print(f"largest difference over the 16 bins {np.abs(share - target).max():.4f}")
