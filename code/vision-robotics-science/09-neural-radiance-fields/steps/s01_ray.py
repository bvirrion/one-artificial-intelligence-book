"""One ray of one camera through the known field of two spheres: 64 samples between 1 and
7.5 m, and where the density is non-zero, against where the ray meets the spheres."""
import numpy as np
from lab.camera import cast
from nerf import FAR, NEAR, SCENE, all_rays, cameras, samples, two_spheres

cam = cameras()[0]
o, d = all_rays([cam])
ray = 16 * 32 + 12                                     # row 16, column 12
t = samples(1, 64)[0]
sigma, rgb = two_spheres(o[ray] + t[:, None] * d[ray])
inside = t[sigma > 0]
print(f"ray from {np.round(o[ray].tolist(), 2).tolist()},"
      f" direction {np.round(d[ray].tolist(), 3).tolist()}")
print(f"64 samples from {NEAR} to {FAR} m, every {(FAR - NEAR) / 64:.4f} m")
print(f"density 40 at samples {inside[0]:.3f} to {inside[-1]:.3f} m ({len(inside)} samples),"
      f" colour {np.round(rgb[sigma > 0][0].tolist(), 2).tolist()}")
_, dist = cast(SCENE, o[ray:ray + 1].double().numpy(), d[ray:ray + 1].double().numpy())
print(f"the ray caster: first surface at {dist[0]:.3f} m")
